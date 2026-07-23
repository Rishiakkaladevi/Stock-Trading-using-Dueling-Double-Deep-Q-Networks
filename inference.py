#!/usr/bin/env python3
"""
inference.py — Run a trained DQN stock-trading model on a CSV data file.

Usage
-----
python inference.py \
    --model  saves/conv-run20bars_vol_cuda/val_reward-0.539.data \
    --data   data/YNDX_160101_161231.csv \
    --bars   20 \
    --volumes

Optional flags
--------------
--cuda          Run inference on GPU
--epsilon       Random action probability (default 0.0 for greedy)
--commission    Commission % per trade (default 0.1)
--output        Path to save trade-log CSV (optional)
--plot          Path to save reward-curve PNG (optional)
"""

import argparse
import pathlib
import sys
import csv

import numpy as np
import torch

from lib import environ, data, models


# ── helpers ──────────────────────────────────────────────────────────────────

ACTION_NAMES = {0: "SKIP", 1: "BUY ", 2: "CLOSE"}
BARS_COUNT   = 20


def build_env(csv_path: pathlib.Path, bars_count: int, volumes: bool,
              commission: float) -> environ.StocksEnv:
    prices = data.load_relative(csv_path)
    return environ.StocksEnv(
        {"INFER": prices},
        bars_count=bars_count,
        commission=commission,
        reset_on_close=False,
        state_1d=True,          # conv model expects (channels, bars)
        random_ofs_on_reset=False,
        reward_on_close=False,
        volumes=volumes,
    )


def load_model(model_path: pathlib.Path, obs_shape, n_actions: int,
               device: torch.device) -> torch.nn.Module:
    net = models.DQNConv1D(obs_shape, n_actions).to(device)
    state_dict = torch.load(model_path, map_location=device)
    net.load_state_dict(state_dict)
    net.eval()
    return net


# ── main loop ────────────────────────────────────────────────────────────────

def run_inference(env, net, device, epsilon: float = 0.0):
    """
    Step through the entire episode with the greedy (or ε-greedy) policy.

    Returns
    -------
    total_reward   : float
    trades         : list[dict]  — one entry per BUY→CLOSE round-trip
    cumulative_rewards : list[float]
    """
    obs, _ = env.reset()

    total_reward = 0.0
    cumulative_rewards: list[float] = []
    trades: list[dict] = []

    position_price: float | None = None
    position_step: int            = 0
    step_idx                      = 0

    while True:
        obs_v = torch.tensor([obs], dtype=torch.float32).to(device)
        with torch.no_grad():
            q_values = net(obs_v)
        action_idx = int(q_values.max(dim=1)[1].item())

        if np.random.random() < epsilon:
            action_idx = env.action_space.sample()

        action    = environ.Actions(action_idx)
        cur_close = env._state._cur_close()

        # ── track trades ──────────────────────────────────────────────────
        if action == environ.Actions.Buy and position_price is None:
            position_price = cur_close
            position_step  = step_idx

        elif action == environ.Actions.Close and position_price is not None:
            pnl = 100.0 * (cur_close / position_price - 1.0)
            trades.append({
                "entry_step":  position_step,
                "exit_step":   step_idx,
                "entry_price": round(position_price, 6),
                "exit_price":  round(cur_close, 6),
                "pnl_%":       round(pnl, 4),
                "hold_bars":   step_idx - position_step,
            })
            position_price = None

        obs, reward, terminated, truncated, _ = env.step(action_idx)
        done = terminated or truncated
        total_reward += reward
        cumulative_rewards.append(total_reward)
        step_idx += 1

        if step_idx % 100 == 0:
            pos_str = f"pos@{position_price:.4f}" if position_price else "flat"
            print(f"  step {step_idx:>5} | action={ACTION_NAMES[action_idx]} "
                  f"| cumrew={total_reward:+.3f} | {pos_str}")

        if done:
            break

    return total_reward, trades, cumulative_rewards


def print_summary(total_reward: float, trades: list[dict], n_steps: int):
    print("\n" + "═" * 54)
    print("  INFERENCE SUMMARY")
    print("═" * 54)
    print(f"  Total steps      : {n_steps}")
    print(f"  Total reward     : {total_reward:+.4f}")
    print(f"  Round-trip trades: {len(trades)}")

    if trades:
        pnls      = [t["pnl_%"] for t in trades]
        wins      = [p for p in pnls if p > 0]
        losses    = [p for p in pnls if p <= 0]
        print(f"  Avg P&L / trade  : {np.mean(pnls):+.4f} %")
        print(f"  Win rate         : {len(wins)/len(trades)*100:.1f}% "
              f"({len(wins)} wins / {len(losses)} losses)")
        print(f"  Best trade       : {max(pnls):+.4f} %")
        print(f"  Worst trade      : {min(pnls):+.4f} %")
        print(f"  Avg hold (bars)  : {np.mean([t['hold_bars'] for t in trades]):.1f}")
    print("═" * 54 + "\n")


def save_trade_log(trades: list[dict], path: pathlib.Path):
    if not trades:
        print("No trades to save.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(trades[0].keys()))
        writer.writeheader()
        writer.writerows(trades)
    print(f"Trade log saved → {path}")


def save_plot(cumulative_rewards: list[float], path: pathlib.Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(cumulative_rewards, linewidth=1.2, color="#00c8ff")
    plt.axhline(0, color="white", linewidth=0.6, linestyle="--", alpha=0.4)
    plt.title("Cumulative Reward During Inference", color="white")
    plt.xlabel("Step", color="white")
    plt.ylabel("Reward (%)", color="white")
    plt.tick_params(colors="white")
    plt.gca().set_facecolor("#0d1117")
    plt.gcf().set_facecolor("#0d1117")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Reward plot saved  → {path}")


# ── entry point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a trained DQN stock-trading model on CSV data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-m", "--model", required=True, type=pathlib.Path,
        help="Path to a .data model checkpoint file.",
    )
    parser.add_argument(
        "-d", "--data", required=True, type=pathlib.Path,
        help="CSV file with OHLCV quotes.",
    )
    parser.add_argument(
        "-b", "--bars", type=int, default=BARS_COUNT,
        help="Number of bars (look-back window) used during training.",
    )
    parser.add_argument(
        "--volumes", default=False, action="store_true",
        help="Enable volume feature channel (must match training setting).",
    )
    parser.add_argument(
        "--cuda", default=False, action="store_true",
        help="Run on GPU.",
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.0,
        help="ε-greedy random action probability (0 = fully greedy).",
    )
    parser.add_argument(
        "--commission", type=float, default=0.1,
        help="Commission per trade in percent.",
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=None,
        help="Save trade log to this CSV path.",
    )
    parser.add_argument(
        "--plot", type=pathlib.Path, default=None,
        help="Save cumulative-reward plot to this PNG path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── validation ────────────────────────────────────────────────────────
    if not args.model.exists():
        sys.exit(f"[ERROR] Model file not found: {args.model}")
    if not args.data.exists():
        sys.exit(f"[ERROR] Data file not found:  {args.data}")

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"\n[inference] device  = {device}")
    print(f"[inference] model   = {args.model}")
    print(f"[inference] data    = {args.data}")
    print(f"[inference] bars    = {args.bars}")
    print(f"[inference] volumes = {args.volumes}")
    print(f"[inference] epsilon = {args.epsilon}\n")

    # ── build env & model ─────────────────────────────────────────────────
    env = build_env(args.data, args.bars, args.volumes, args.commission)
    net = load_model(args.model, env.observation_space.shape,
                     env.action_space.n, device)

    print(f"Model loaded  : {type(net).__name__}")
    print(f"Obs shape     : {env.observation_space.shape}")
    print(f"Action space  : {env.action_space.n}  (Skip / Buy / Close)\n")
    print("Running episode …\n")

    # ── run ───────────────────────────────────────────────────────────────
    total_reward, trades, cum_rewards = run_inference(
        env, net, device, epsilon=args.epsilon)

    print_summary(total_reward, trades, len(cum_rewards))

    if args.output:
        save_trade_log(trades, args.output)

    if args.plot:
        save_plot(cum_rewards, args.plot)


if __name__ == "__main__":
    main()
