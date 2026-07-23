# Stock Trading with Reinforcement Learning

> A **Deep Q-Network (DQN)** agent that learns to trade stocks using a 1-D convolutional
> architecture, trained with experience replay and a dueling network head.

---

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Quick Start — Local](#quick-start--local)
- [Quick Start — Docker](#quick-start--docker)
- [Inference](#inference)
- [Training](#training)
- [Monitoring (TensorBoard)](#monitoring-tensorboard)
- [Models](#models)
- [Data Format](#data-format)
- [Configuration Reference](#configuration-reference)
- [Results](#results)

---

## Overview

This project implements a **Dueling Double DQN** agent for stock trading.
The agent operates in a custom Gymnasium environment (`StocksEnv`) and can choose
from three actions at every bar:

| Action | Description |
|--------|-------------|
| `SKIP`  | Hold current position (or stay flat) |
| `BUY`   | Open a long position at the current close price |
| `CLOSE` | Close the open position and realise P&L |

Three model architectures are provided:

| Architecture | File | Notes |
|---|---|---|
| **DQNConv1D** | `train_model_conv.py` | 1-D conv encoder (recommended) |
| **SimpleFFDQN** | `train_model.py` | Feed-forward baseline |
| **DQNRNN** | `train_model_rnn.py` | LSTM encoder |

---

## Project Structure

```
.
├── data/                    # OHLCV CSV price files
├── saves/                   # Model checkpoints (git-ignored)
├── runs/                    # TensorBoard logs   (git-ignored)
├── outputs/                 # Inference outputs  (trade logs, plots)
├── lib/
│   ├── data.py              # CSV loading & price normalisation
│   ├── environ.py           # Custom Gymnasium StocksEnv
│   ├── models.py            # DQNConv1D / SimpleFFDQN / DQNRNN
│   ├── common.py            # Loss, replay, ignite helpers
│   └── validation.py        # Episode-based validation runner
├── inference.py             # ← Run a trained model on new data
├── train_model_conv.py      # ← Train the Conv1D model
├── train_model.py           # Train the FF model
├── train_model_rnn.py       # Train the RNN model
├── run_model.py             # Legacy visualisation script
├── check_env.py             # Sanity-check the Gym environment
├── Dockerfile               # Multi-stage Docker build
├── docker-compose.yml       # One-command deployment
├── requirements.txt         # Local (Colab / GPU) deps
└── requirements-docker.txt  # Docker CPU-only deps (includes torch)
```

---

## Quick Start — Local

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

> **GPU (Colab / local CUDA):** PyTorch is NOT listed in `requirements.txt` —
> install it separately from [pytorch.org](https://pytorch.org/get-started/locally/)
> with the correct CUDA version first.

```bash
# Step 1 — ptan without its broken ignite pin
pip install --no-deps ptan==0.8.1

# Step 2 — patch ptan's broken SB3 import
python - <<'EOF'
import site, pathlib
wrappers = pathlib.Path(site.getsitepackages()[0]) / "ptan/common/wrappers.py"
text = "\n".join(l for l in wrappers.read_text().splitlines() if "stable_baselines3" not in l)
wrappers.write_text(text)
print("ptan patched OK")
EOF

# Step 3 — remaining deps
pip install -r requirements.txt
```

### 3. Run inference

```bash
python inference.py \
  --model  saves/conv-run20bars_vol_cuda/val_reward-0.539.data \
  --data   data/YNDX_160101_161231.csv \
  --bars   20 \
  --volumes \
  --output outputs/trade_log.csv \
  --plot   outputs/reward_curve.png
```

---

## Quick Start — Docker

> Docker handles **all** dependency installation automatically.

### Build & run inference in one command

```bash
# Build the image
docker compose build

# Run inference with default settings
docker compose run --rm inference
```

Outputs (`trade_log.csv` + `reward_curve.png`) will appear in the `./outputs/` folder.

### Override data / model without rebuilding

```bash
MODEL_PATH=saves/conv-run20bars_vol_cuda/val_reward-0.539.data \
DATA_FILE=data/YNDX_150101_151231.csv \
docker compose run --rm inference
```

---

## Inference

```
usage: inference.py [-h] -m MODEL -d DATA [-b BARS] [--volumes] [--cuda]
                    [--epsilon EPSILON] [--commission COMMISSION]
                    [--output OUTPUT] [--plot PLOT]

options:
  -m, --model       Path to .data checkpoint  (required)
  -d, --data        CSV file with OHLCV quotes (required)
  -b, --bars        Look-back window size       (default: 20)
  --volumes         Enable volume feature channel
  --cuda            Run on GPU
  --epsilon         ε-greedy random prob        (default: 0.0)
  --commission      Commission % per trade      (default: 0.1)
  --output          Save trade log to CSV
  --plot            Save cumulative reward curve PNG
```

### Sample output

```
[inference] device  = cpu
[inference] model   = saves/conv-run20bars_vol_cuda/val_reward-0.539.data
[inference] data    = data/YNDX_160101_161231.csv

  step   100 | action=SKIP  | cumrew=+0.042 | flat
  step   200 | action=BUY   | cumrew=+0.190 | flat
  ...

══════════════════════════════════════════════════════
  INFERENCE SUMMARY
══════════════════════════════════════════════════════
  Total steps      : 495
  Total reward     : +0.539
  Round-trip trades: 12
  Avg P&L / trade  : +0.0450 %
  Win rate         : 66.7% (8 wins / 4 losses)
  Best trade       : +0.2130 %
  Worst trade      : -0.0980 %
  Avg hold (bars)  : 18.3
══════════════════════════════════════════════════════
```

---

## Training

```bash
# Local
python train_model_conv.py --run my-run --data data/YNDX_160101_161231.csv

# Docker
docker compose run --rm train
```

Key hyper-parameters (edit in `train_model_conv.py`):

| Parameter | Default | Description |
|---|---|---|
| `BARS_COUNT` | 20 | Look-back window |
| `BATCH_SIZE` | 32 | Mini-batch size |
| `EPS_START / FINAL` | 1.0 → 0.1 | ε-greedy schedule |
| `EPS_STEPS` | 1 000 000 | Steps for ε decay |
| `GAMMA` | 0.99 | Discount factor |
| `REPLAY_SIZE` | 100 000 | Replay buffer capacity |
| `LEARNING_RATE` | 0.0001 | Adam LR |

---

## Monitoring (TensorBoard)

```bash
# Start TensorBoard (reads ./runs/ automatically)
docker compose up tensorboard

# Then open in browser:
# http://localhost:6006
```

---

## Models

| Class | Input shape | Notes |
|---|---|---|
| `DQNConv1D` | `(6, bars)` with vol / `(5, bars)` without | Two Conv1d layers + dueling heads |
| `SimpleFFDQN` | `(4*bars+2,)` | Fully-connected dueling DQN |
| `DQNRNN` | `(6, bars)` / `(5, bars)` | LSTM + dueling heads |

---

## Data Format

CSV files must have these header columns (FINAM export format):

```
<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>
```

The loader auto-converts prices to **relative returns** with respect to the open price.

---

## Configuration Reference

All runtime settings can be passed as environment variables when using Docker Compose:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `saves/conv-run20bars_vol_cuda/val_reward-0.539.data` | Checkpoint |
| `DATA_FILE` | `data/YNDX_160101_161231.csv` | Input CSV |
| `BARS` | `20` | Look-back window |
| `EPSILON` | `0.0` | ε-greedy exploration |
| `COMMISSION` | `0.1` | Trade commission % |
| `RUN_NAME` | `docker-run` | Training run name |
| `TRAIN_DATA` | `data/YNDX_160101_161231.csv` | Training CSV |
| `VAL_DATA` | `data/YNDX_150101_151231.csv` | Validation CSV |

---

## Results

Best checkpoints (saved under `saves/conv-run20bars_vol_cuda/`):

| Checkpoint | Metric |
|---|---|
| `val_reward-0.539.data` | Validation episode reward = **+0.539** |
| `val_reward-0.346.data` | Validation episode reward = **+0.346** |

> **Note:** Model files are excluded from version control via `.gitignore`.
> Download / generate them by running training first.

---

## License

MIT
