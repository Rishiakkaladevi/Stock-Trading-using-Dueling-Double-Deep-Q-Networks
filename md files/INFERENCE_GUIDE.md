# Inference Guide — Deploying the Trained Model in a Real Environment

> How to take a saved `.data` model file and use it to make real (or paper) trading decisions
> using live market data.

---

## Table of Contents

1. [What Inference Means Here](#1-what-inference-means-here)
2. [The Inference Pipeline](#2-the-inference-pipeline)
   - [Step 1 — Load the Trained Model](#step-1--load-the-trained-model)
   - [Step 2 — Fetch Live OHLC Data](#step-2--fetch-live-ohlc-data)
   - [Step 3 — Convert to Relative Prices](#step-3--convert-to-relative-prices)
   - [Step 4 — Build the State Vector](#step-4--build-the-state-vector)
   - [Step 5 — Run the Model → Get Action](#step-5--run-the-model--get-action)
   - [Step 6 — Execute the Action via Broker API](#step-6--execute-the-action-via-broker-api)
3. [Full Production Loop](#3-full-production-loop)
4. [Real-World Gaps to Be Aware Of](#4-real-world-gaps-to-be-aware-of)

---

## 1. What Inference Means Here

The model is a **decision engine**. Given the last N bars of price data and whether
you currently hold a position, it outputs one of three actions:

| Action Index | Action | Meaning              |
|:---:|---|---|
| `0` | `Skip`  | Do nothing this bar  |
| `1` | `Buy`   | Open a long position |
| `2` | `Close` | Exit the position    |

During training the agent consumed data from a CSV file through `StocksEnv`.
In production, you simply **replace the CSV with a live API call** — everything
else (encoding, model forward pass, action logic) stays identical.

```
Training:   CSV file  →  StocksEnv  →  agent learns
Inference:  Live API  →  same encoding  →  same agent  →  real order placed
```

---

## 2. The Inference Pipeline

### Step 1 — Load the Trained Model

Do this **once at startup**. Point to whichever `.data` file was saved during training
(either the best mean-value checkpoint or the best validation-reward checkpoint).

```python
import torch
from lib import models

BARS_COUNT = 10        # must match what was used during training
OBS_LEN    = 32        # 3 * BARS_COUNT + 2  (h, l, c per bar + position flag + rel_profit)
ACTIONS_N  = 3         # Skip, Buy, Close

net = models.SimpleFFDQN(obs_len=OBS_LEN, actions_n=ACTIONS_N)
net.load_state_dict(
    torch.load("saves/simple-myrun/val_reward-12.345.data",
               map_location="cpu")
)
net.eval()   # disables any training-time noise (important!)
```

> [!IMPORTANT]
> `BARS_COUNT` must be **exactly the same** value used when `train_model.py` was run.
> A mismatch will silently produce wrong-sized inputs and garbage predictions.

---

### Step 2 — Fetch Live OHLC Data

Pull the **last `BARS_COUNT` completed bars** from a market data source.
The example below uses `yfinance` (free, no account needed) for daily bars:

```python
import yfinance as yf
import numpy as np

BARS_COUNT = 10

ticker = yf.Ticker("YNDX")
df = ticker.history(period="20d", interval="1d")   # fetch extra rows as buffer
df = df.tail(BARS_COUNT)                           # keep exactly last 10 bars

opens  = df['Open'].values.astype('float32')   # shape: (10,)
highs  = df['High'].values.astype('float32')   # shape: (10,)
lows   = df['Low'].values.astype('float32')    # shape: (10,)
closes = df['Close'].values.astype('float32')  # shape: (10,)
```

For **intraday** trading you'd switch `interval` to `"1m"`, `"5m"`, etc.

---

### Step 3 — Convert to Relative Prices

This **must mirror** `data.prices_to_relative()` exactly — the model was trained
on relative values, so live data must be encoded the same way.

```python
# Relative to each bar's own open price (same formula as data.py)
rel_high  = (highs  - opens) / opens   # e.g. open=100, high=102  → +0.020
rel_low   = (lows   - opens) / opens   # e.g. open=100, low=99    → -0.010
rel_close = (closes - opens) / opens   # e.g. open=100, close=101 → +0.010
```

**Concrete example for one bar:**

| Field | Absolute | Formula         | Relative |
|-------|----------|-----------------|----------|
| open  | 100.00   | kept as-is      | 100.00   |
| high  | 102.00   | (102−100)/100   | +0.0200  |
| low   | 99.00    | (99−100)/100    | −0.0100  |
| close | 101.00   | (101−100)/100   | +0.0100  |

---

### Step 4 — Build the State Vector

Mirrors `State.encode()` in `environ.py`. The vector has `3 × 10 + 2 = 32` elements:

```python
state = []
for i in range(BARS_COUNT):        # oldest bar first → newest bar last
    state.append(rel_high[i])
    state.append(rel_low[i])
    state.append(rel_close[i])

# Position metadata (track these yourself across bars)
state.append(float(have_position))  # 1.0 if holding shares, else 0.0
if have_position:
    current_close = closes[-1]
    rel_profit = current_close / buy_price - 1.0
else:
    rel_profit = 0.0
state.append(rel_profit)

state = np.array(state, dtype=np.float32)  # shape: (32,)
```

**State vector layout:**

```
Index  0–2    : [high, low, close] of bar t-9  (oldest)
Index  3–5    : [high, low, close] of bar t-8
  ...
Index 27–29   : [high, low, close] of bar t    (most recent)
Index 30      : have_position flag  (0.0 or 1.0)
Index 31      : unrealised relative profit      (0.0 if not holding)
```

---

### Step 5 — Run the Model → Get Action

```python
import torch

obs_v = torch.tensor([state])           # shape: (1, 32)

with torch.no_grad():                   # no gradients needed at inference
    q_values = net(obs_v)               # shape: (1, 3)

action_idx = q_values.max(dim=1)[1].item()   # scalar: 0, 1, or 2

action_names = {0: "SKIP", 1: "BUY", 2: "CLOSE"}
print(f"Q-values: {q_values}")
print(f"Decision: {action_names[action_idx]}")
```

**Example output:**
```
Q-values: tensor([[ 1.823,  2.541,  1.102 ]])
Decision: BUY
```

---

### Step 6 — Execute the Action via Broker API

#### Option A — Zerodha Kite (India)

```python
from kiteconnect import KiteConnect

kite = KiteConnect(api_key="YOUR_API_KEY")
kite.set_access_token("YOUR_ACCESS_TOKEN")

if action_idx == 1 and not have_position:          # BUY signal
    kite.place_order(
        tradingsymbol="YANDEX",
        exchange="NSE",
        transaction_type=kite.TRANSACTION_TYPE_BUY,
        quantity=10,
        order_type=kite.ORDER_TYPE_MARKET,
        product=kite.PRODUCT_MIS
    )
    have_position = True
    buy_price     = closes[-1]

elif action_idx == 2 and have_position:            # CLOSE signal
    kite.place_order(
        tradingsymbol="YANDEX",
        exchange="NSE",
        transaction_type=kite.TRANSACTION_TYPE_SELL,
        quantity=10,
        order_type=kite.ORDER_TYPE_MARKET,
        product=kite.PRODUCT_MIS
    )
    have_position = False
    buy_price     = 0.0

# action_idx == 0 → SKIP → do nothing
```

#### Option B — Alpaca (US markets, paper trading)

```python
import alpaca_trade_api as tradeapi

api = tradeapi.REST("KEY_ID", "SECRET_KEY", base_url="https://paper-api.alpaca.markets")

if action_idx == 1 and not have_position:
    api.submit_order(symbol="YNDX", qty=10, side="buy",
                     type="market", time_in_force="gtc")
    have_position = True
    buy_price     = closes[-1]

elif action_idx == 2 and have_position:
    api.submit_order(symbol="YNDX", qty=10, side="sell",
                     type="market", time_in_force="gtc")
    have_position = False
    buy_price     = 0.0
```

---

## 3. Full Production Loop

```python
import time

have_position = False
buy_price     = 0.0

while market_is_open():
    # 1. Fetch last BARS_COUNT bars
    df = fetch_latest_bars("YNDX", count=BARS_COUNT)

    # 2. Relative encoding
    rel_high, rel_low, rel_close = encode_relative(df)

    # 3. Build state vector (32,)
    state = build_state(rel_high, rel_low, rel_close, have_position, buy_price, df['Close'].values[-1])

    # 4. Model inference
    obs_v      = torch.tensor([state])
    with torch.no_grad():
        q_values = net(obs_v)
    action_idx = q_values.max(dim=1)[1].item()

    # 5. Execute order
    have_position, buy_price = execute_action(action_idx, have_position, buy_price, df['Close'].values[-1])

    # 6. Wait for next bar
    time.sleep(bar_interval_seconds)
```

```
Every market bar:
  ┌─────────────────────────────────────────────┐
  │  1. Fetch last 10 bars from broker/API      │
  │  2. Relative encode  →  shape (10, 3)       │
  │  3. Build state      →  shape (32,)         │
  │  4. net.forward()    →  Q-values (1, 3)     │
  │  5. argmax           →  action {0, 1, 2}    │
  │  6. Place order via broker API              │
  │  7. Update have_position, buy_price         │
  └─────────────────────────────────────────────┘
  Wait for next bar → repeat
```

---

## 4. Real-World Gaps to Be Aware Of

| Issue | What it means | Mitigation |
|---|---|---|
| **Encoding must match training exactly** | Even a small difference (e.g. wrong window size) will silently break the model | Keep `BARS_COUNT` constant; write a unit test that checks encoded shape |
| **Commission rate** | Model trained with `0.1%` commission; your broker may charge more | Retrain with the real commission percentage |
| **Slippage** | Market orders fill at a slightly different price than the last close | Use limit orders or account for slippage in position sizing |
| **Overfitting to YNDX 2016** | The model saw one stock, one year — may not generalise | Retrain on more diverse data or fine-tune on the target stock |
| **No position sizing** | The model says *when* to trade, not *how much* | Add a separate risk management layer (e.g. fixed fraction, Kelly criterion) |
| **No stop-loss** | The model has no explicit downside protection | Add hard stop-loss rules outside the model |
| **Stale model** | Markets change over time (regime shifts) | Periodically retrain or fine-tune on recent data |
| **Intraday vs daily** | Training used daily bars; running it on 1-minute bars is a distribution mismatch | Keep inference bar frequency consistent with training |

> [!WARNING]
> **Never run a model trained only on backtested data with real money without extensive
> paper trading first.** Use a paper trading account (e.g. Alpaca paper API, Zerodha
> sandbox) until you have statistically significant evidence of live performance.

---

*Related files: [`run_model.py`](run_model.py) — CLI backtesting script |
[`lib/validation.py`](lib/validation.py) — in-training evaluation |
[`TRAINING_WALKTHROUGH.md`](TRAINING_WALKTHROUGH.md) — full training pipeline*
