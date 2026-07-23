# 📈 Stock Trading Using Reinforcement Learning — Complete Project Guide

> A beginner-friendly, in-depth guide to understanding both the **stock market concepts** and **the code** behind this RL-based automated trading agent.

---

## Table of Contents

1. [What Does This Project Do?](#1-what-does-this-project-do)
2. [Stock Market Concepts You Need to Know](#2-stock-market-concepts-you-need-to-know)
   - 2.1 OHLCV Data (Candles)
   - 2.2 Orders: Buy, Hold, Sell
   - 2.3 Position & Open Price
   - 2.4 Brokerage Commission
   - 2.5 Profit & Loss (P&L)
   - 2.6 Episode / Trading Session
3. [Reinforcement Learning Concepts](#3-reinforcement-learning-concepts)
   - 3.1 What is RL?
   - 3.2 Agent, Environment, State, Action, Reward
   - 3.3 Q-Learning & Deep Q-Networks (DQN)
   - 3.4 Dueling DQN Architecture
   - 3.5 Experience Replay Buffer
   - 3.6 Epsilon-Greedy Exploration
   - 3.7 Target Network
   - 3.8 Multi-step Reward (N-step Return)
   - 3.9 Double DQN
   - 3.10 Noisy Nets (Exploration via Noise)
4. [Project Architecture Overview](#4-project-architecture-overview)
5. [Folder & File Breakdown](#5-folder--file-breakdown)
   - 5.1 `data/` — Raw Price Data
   - 5.2 `lib/data.py` — Data Loading & Preprocessing
   - 5.3 `lib/environ.py` — The Trading Environment (OpenAI Gym)
   - 5.4 `lib/models.py` — Neural Network Models
   - 5.5 `lib/common.py` — Shared Training Utilities
   - 5.6 `lib/validation.py` — Model Validation Logic
   - 5.7 `lib/__init__.py` — Package Marker
   - 5.8 `train_model.py` — Training with Feed-Forward DQN
   - 5.9 `train_model_conv.py` — Training with 1D-Conv DQN
   - 5.10 `run_model.py` — Running a Trained Model
   - 5.11 `tests/test_data.py` — Unit Tests for Data Module
   - 5.12 `tests/test_environ.py` — Unit Tests for Environment
6. [Key Hyperparameters Explained](#6-key-hyperparameters-explained)
7. [How to Run the Project](#7-how-to-run-the-project)
8. [Reading the Results](#8-reading-the-results)
9. [Glossary Quick Reference](#9-glossary-quick-reference)

---

## 1. What Does This Project Do?

This project builds an **automated stock trader** powered by **Deep Reinforcement Learning (DQN)**. Instead of a human deciding when to buy and sell, a neural network **learns** those decisions by itself through trial and error on real historical stock price data.

**The stock used** is `YNDX` — Yandex (a major Russian tech company), using 2015 and 2016 data.

**The goal**: maximize the total profit (expressed as a percentage return) over a trading session.

**Two variants** of the model are provided:
- `train_model.py` — uses a flat (feed-forward) neural network
- `train_model_conv.py` — uses a 1D Convolutional neural network (detects *patterns* in a sequence of bars)

---

## 2. Stock Market Concepts You Need to Know

### 2.1 OHLCV Data (Candles)

Every row in the CSV represents one **time bar** (e.g., one minute, one day). Each bar has 5 values:

| Field  | Meaning                                              |
|--------|------------------------------------------------------|
| Open   | Price when the bar period started                   |
| High   | Highest price reached during the bar                |
| Low    | Lowest price reached during the bar                 |
| Close  | Price when the bar period ended                     |
| Volume | Number of shares/contracts traded during the bar    |

**OHLCV** stands for Open, High, Low, Close, Volume. These are also called **candlestick data** because traders often visualize them as candles on a chart.

> **Example**: If a stock opens at ₹100, rises to ₹115, drops to ₹95, and closes at ₹110 — then O=100, H=115, L=95, C=110.

### 2.2 Orders: Buy, Hold, Sell

In this project the agent can take **3 actions** at each bar:

| Action | Code Name | What It Means                                             |
|--------|-----------|-----------------------------------------------------------|
| 0      | `Skip`    | Do nothing. Hold current position (or stay out of market) |
| 1      | `Buy`     | Enter the market: buy shares at the current close price  |
| 2      | `Close`   | Exit the market: sell all shares at the current close price |

Note: The agent can **only hold or not hold** — no shorting (betting that price goes down).

### 2.3 Position & Open Price

- **Position** = "Are we currently in the market?"
  - `have_position = True` → we bought shares and hold them
  - `have_position = False` → we have no shares
- **Open price** = the price at which we bought. Used to calculate profit when we sell.

### 2.4 Brokerage Commission

Every real trade costs money — the broker takes a **commission**. In this project it defaults to **0.1%** per trade (buy or sell). This is subtracted from the reward when an order is placed.

> **Why it matters**: Without commission, an agent could learn to spam buy/sell and still get rewards. Commission teaches the agent that *unnecessary trades lose money*.

### 2.5 Profit & Loss (P&L)

Profit on a closed trade is calculated as:

```
Profit (%) = (sell_price / buy_price - 1) × 100
```

The reward returned by the environment is expressed in **percentage terms**, not dollar terms. So a +1.0 reward means +1% gain.

### 2.6 Episode / Trading Session

An **episode** = one complete trading session, from start to end.

- The agent starts at a random offset in the price data.
- It takes one action per bar.
- The episode ends when:
  - The data runs out, OR
  - Maximum steps (`1000` bars) are reached, OR
  - (Optionally) when the agent closes its position (`reset_on_close=True`)

---

## 3. Reinforcement Learning Concepts

### 3.1 What is RL?

Reinforcement Learning is a type of machine learning where an **agent** learns to make decisions by interacting with an **environment**. There is no labeled dataset — instead, the agent learns from **rewards** (positive feedback for good actions, negative for bad).

Think of teaching a dog tricks: you don't tell it *how* to sit; you give it a treat when it does, and it figures out the pattern.

### 3.2 Agent, Environment, State, Action, Reward

| Term        | In RL Theory                                                  | In This Project                                       |
|-------------|---------------------------------------------------------------|-------------------------------------------------------|
| Environment | The world the agent lives in                                  | The stock market (historical price data)              |
| State       | What the agent currently "sees"                               | Last N bars of price data + whether it holds a position |
| Action      | What the agent does                                           | Skip / Buy / Close                                    |
| Reward      | Signal telling the agent if it did well                       | Profit % from the trade                               |
| Agent       | The decision maker                                            | The neural network (DQN)                              |

**The Loop**:
```
State → Agent picks Action → Environment gives Reward + Next State → repeat
```

### 3.3 Q-Learning & Deep Q-Networks (DQN)

**Q-learning** is a method to learn a *Q-function*: `Q(state, action)` = the total expected future reward if you are in `state` and take `action`.

The agent always picks the action with the **highest Q-value**.

**DQN (Deep Q-Network)** replaces the Q-table with a **neural network** that takes the state as input and outputs Q-values for all possible actions.

**The Bellman Equation** (how Q is updated):
```
Q(s, a) = reward + γ × max(Q(next_state, all_actions))
```

Where `γ` (gamma) is the **discount factor** — how much future rewards matter (0 = only care about now, 1 = care equally about future).

### 3.4 Dueling DQN Architecture

Both `SimpleFFDQN` and `DQNConv1D` in this project use the **Dueling DQN** architecture.

Instead of directly outputting Q-values, the network splits into two streams:

```
            ┌──────────────────┐
            │  Value Stream    │  → V(s): How good is this state?
Input ──►   │  fc_val          │
            └──────────────────┘
                                     Q(s,a) = V(s) + A(s,a) - mean(A)
            ┌──────────────────┐
            │ Advantage Stream │  → A(s,a): How much better is action a vs average?
            │  fc_adv          │
            └──────────────────┘
```

**Why this helps**: Sometimes all actions are equally bad — in that case, learning V(s) independently makes training more stable.

### 3.5 Experience Replay Buffer

The agent doesn't learn from experiences *immediately*. Instead, it stores them in a **replay buffer** (a big memory bank), then samples **random mini-batches** to train on.

**Why random sampling?**
- Consecutive experiences are correlated (price at bar 10 is similar to bar 11), which confuses the network.
- Random sampling breaks this correlation, making training more stable.

In this project:
- Buffer size: `100,000` transitions
- We first fill the buffer with `10,000` experiences before training starts

### 3.6 Epsilon-Greedy Exploration

The agent faces an **exploration vs exploitation dilemma**:
- **Exploit**: always pick the best known action (greedily)
- **Explore**: try random actions to discover new strategies

**Epsilon-Greedy** strategy:
- With probability `ε`, pick a random action (explore)
- With probability `1-ε`, pick the best action (exploit)

In this project:
- `ε` starts at `1.0` (100% random at first)
- `ε` decays linearly to `0.1` (10% random) over `1,000,000` steps
- After training, `run_model.py` uses `ε = 0.02` (2% random — almost fully greedy)

### 3.7 Target Network

When training the network, we compute:
```
Target = reward + γ × max Q(next_state)
```

But if the same network is used for both *predicting* Q-values and *computing the target*, training becomes unstable (you're chasing a moving target).

The solution: a **target network** — a frozen copy of the main network, updated only every **1,000 iterations** (not every step). This makes the target stable during updates.

### 3.8 Multi-step Reward (N-step Return)

Instead of using just the immediate reward:
```
Target = r₁ + γ × Q(s₂)
```

We use **2-step returns** (`REWARD_STEPS = 2`):
```
Target = r₁ + γ × r₂ + γ² × Q(s₃)
```

This propagates rewards further back, helping the agent learn from sequences of decisions more effectively.

### 3.9 Double DQN

Standard DQN tends to **overestimate** Q-values (it always picks the max, which has noise).

**Double DQN** fix: use the *main network* to select the best next action, but use the *target network* to evaluate its Q-value:

```python
# Select action using main network
next_state_actions = net(next_states_v).max(1)[1]
# Evaluate it using target network
next_state_values = tgt_net(next_states_v).gather(1, next_state_actions...)
```
This is exactly what `calc_loss()` in `common.py` does.

### 3.10 Noisy Nets (Exploration via Noise)

`NoisyLinear` in `models.py` is an alternative exploration strategy. Instead of epsilon-greedy, noise is added **directly to the network weights**. The network learns to reduce the noise when it's confident, providing *adaptive exploration*.

> Note: `NoisyLinear` is defined but not used in the main training scripts — it's available for experimentation.

---

## 4. Project Architecture Overview

```
stocktradingusingrl/
│
├── data/                         ← Raw CSV price files (YNDX stock)
│   ├── ch08-small-quotes.tgz     ← Compressed archive of CSV files
│   └── unpack_data.sh            ← Script to extract the archive
│
├── lib/                          ← Core library (reusable modules)
│   ├── __init__.py               ← Makes lib/ a Python package
│   ├── data.py                   ← CSV loading & price normalization
│   ├── environ.py                ← OpenAI Gym trading environment
│   ├── models.py                 ← DQN neural network architectures
│   ├── common.py                 ← Loss calculation, training helpers
│   └── validation.py             ← Model evaluation logic
│
├── tests/                        ← Unit tests
│   ├── test_data.py              ← Tests for data.py
│   └── test_environ.py           ← Tests for environ.py
│
├── train_model.py                ← Train using feed-forward DQN
├── train_model_conv.py           ← Train using 1D-Conv DQN
└── run_model.py                  ← Run a saved model on test data
```

**Data Flow During Training**:
```
CSV File
  ↓ data.read_csv()
Raw Prices (OHLCV numpy arrays)
  ↓ data.prices_to_relative()
Normalized Prices (relative to open price)
  ↓ environ.StocksEnv
OpenAI Gym Environment
  ↓ ptan.ExperienceSourceFirstLast
Experience (state, action, reward, next_state)
  ↓ ptan.ExperienceReplayBuffer
Replay Buffer (100k transitions)
  ↓ common.batch_generator()
Mini-batches (32 samples)
  ↓ common.calc_loss()
MSE Loss (Double DQN Bellman target)
  ↓ optimizer.step()
Updated Neural Network
```

---

## 5. Folder & File Breakdown

---

### 5.1 `data/` — Raw Price Data

**`ch08-small-quotes.tgz`**
A compressed archive containing the CSV price data files. These follow a naming pattern:
```
YNDX_160101_161231.csv   →  Yandex, from 2016-Jan-01 to 2016-Dec-31  (training)
YNDX_150101_151231.csv   →  Yandex, from 2015-Jan-01 to 2015-Dec-31  (validation)
```

**`unpack_data.sh`**
A shell script (for Linux/Mac) to extract the `.tgz` archive. On Windows, you can use 7-Zip or WinRAR.

**CSV File Format**:
```
<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>
20160104,100000,826.3,831.4,824.5,825.0,4120
```

---

### 5.2 `lib/data.py` — Data Loading & Preprocessing

This file handles reading CSV price files and converting raw prices to a normalized form the neural network can learn from.

#### `Prices` namedtuple (Line 8)
```python
Prices = collections.namedtuple('Prices', field_names=['open', 'high', 'low', 'close', 'volume'])
```
A simple data container holding 5 numpy arrays (one per price field).

---

#### `read_csv(file_name, sep=',', filter_data=True, fix_open_price=False)` (Lines 11–53)

Reads a CSV file and returns a `Prices` namedtuple.

| Feature              | What it does                                                                    |
|----------------------|---------------------------------------------------------------------------------|
| Auto-detect separator| Tries `,` first; if `<OPEN>` column not found, retries with `;`                |
| Filter flat bars     | Bars where O=H=L=C (no movement) are dropped — these are data gaps              |
| Fix open price       | (Optional) Forces each bar's open to equal the previous bar's close             |

**Step by step**:
- Opens the file and reads the header row to find column indices for OPEN, HIGH, LOW, CLOSE, VOL.
- Loops through every row, converts values to floats, stores in lists.
- At the end, wraps the lists as numpy float32 arrays inside a `Prices` namedtuple.

---

#### `prices_to_relative(prices)` (Lines 56–66)

**This is crucial for the neural network to generalize across different price scales.**

Converts absolute prices to prices *relative to the open price*:
```
rel_high  = (high  - open) / open
rel_low   = (low   - open) / open
rel_close = (close - open) / open
```

> **Why?** A stock at ₹800 moving +₹5 is very different from a stock at ₹50 moving +₹5. By expressing everything as *fractions of the open price*, the network learns patterns that work across any price level.

---

#### `load_relative(csv_file)` (Line 69–70)

Convenience wrapper: reads CSV and immediately converts to relative prices.

---

#### `price_files(dir_name)` (Lines 73–77)

Returns a list of all `.csv` files in a given directory (uses glob pattern `*.csv`).

---

#### `load_year_data(year, basedir='data')` (Lines 80–85)

Loads all CSV files matching a given year (e.g., `*_16*.csv` for 2016). Returns a dict of `{filename: Prices}`.

---

### 5.3 `lib/environ.py` — The Trading Environment (OpenAI Gym)

This is the **heart** of the project. It defines the trading environment that the RL agent interacts with.

#### `Actions` enum (Lines 14–17)
```python
class Actions(enum.Enum):
    Skip  = 0   # Do nothing
    Buy   = 1   # Enter position
    Close = 2   # Exit position
```
Defines the 3 possible actions the agent can take. Using an `Enum` makes the code readable.

---

#### `class State` (Lines 20–116) — The Flat State

Holds the current trading state and encodes it as a numpy array for the network.

**`__init__` parameters**:
| Parameter        | What it controls                                        |
|------------------|---------------------------------------------------------|
| `bars_count`     | How many historical bars are included in the state      |
| `commission_perc`| Commission % deducted on each trade                    |
| `reset_on_close` | If True, episode ends when position is closed           |
| `reward_on_close`| If True, profit is given only at close (not per step)  |
| `volumes`        | Whether to include volume data in the state             |

**`shape` property (Lines 44–50)**:
Returns the shape of the state vector:
- With volumes: `4 × bars_count + 2` (H, L, C, V per bar + position flag + unrealized profit)
- Without volumes: `3 × bars_count + 2` (H, L, C per bar + position flag + unrealized profit)

**`reset(prices, offset)` (Lines 36–42)**:
Resets the state for a new episode:
- Sets `have_position = False` (start with no shares)
- Sets `open_price = 0.0`
- Stores the prices data and the starting bar index (`offset`)

**`encode()` (Lines 52–75)** — State → Numpy Array:
Converts the current market situation into a flat numpy array:
```
[H1, L1, C1, (V1,)  H2, L2, C2, (V2,)  ...  H_n, L_n, C_n, (V_n,)  position, unrealized_profit]
```
- `position`: 1.0 if holding shares, 0.0 if not
- `unrealized_profit`: `(current_close / open_price) - 1.0` (fraction profit so far)

**`_cur_close()` (Lines 77–83)**:
Calculates the *actual* (de-normalized) close price for the current bar:
```python
return open * (1.0 + rel_close)
```
Remember that prices are stored in relative form, so we convert back to absolute.

**`step(action)` (Lines 85–116)** — The Core Logic:
```
If action == Buy  and  no position  →  enter position, pay commission
If action == Close and  have position →  exit position, pay commission, book profit
Always advance offset by 1 bar
If now holding position → add per-step unrealized profit to reward (optional)
Check if done (end of data reached)
```

---

#### `class State1D(State)` (Lines 119–145) — 2D State for Convolution

A subclass of `State` that reorganizes the data into a 2D array of shape `(channels, bars_count)`:
```
Row 0: all High values
Row 1: all Low values
Row 2: all Close values
Row 3: all Volume values (if enabled)
Row 4: position flag (broadcast to all bars)
Row 5: unrealized profit (broadcast to all bars)
```
This format is designed for **1D convolution** — the network slides a kernel along the time axis to detect patterns like "three consecutive rising bars".

---

#### `class StocksEnv(gym.Env)` (Lines 148–215)

The main environment class, inheriting from OpenAI Gym's `Env`. This makes it compatible with any RL framework that supports Gym.

**`__init__` (Lines 152–172)**:
- Accepts a dict of `{instrument_name: Prices}` — can contain multiple stocks
- Creates either a `State` or `State1D` based on `state_1d` flag
- Defines `action_space` (Discrete, 3 choices) and `observation_space` (Box)

**`reset()` (Lines 174–186)**:
Starting a new episode:
1. Randomly picks one instrument (stock) from the available data
2. Picks a random starting offset (to avoid always starting at the beginning)
3. Resets the internal `State` object
4. Returns the initial encoded state

**`step(action_idx)` (Lines 188–196)**:
One step in the environment:
1. Converts integer action index to `Actions` enum
2. Calls `self._state.step(action)` to compute reward and done flag
3. Encodes the new state
4. Returns `(obs, reward, done, info)`

**`from_dir(data_dir, **kwargs)` (Lines 209–215)**:
Class method to create a `StocksEnv` from an entire directory of CSV files. Loads all CSV files and creates a multi-stock environment.

---

### 5.4 `lib/models.py` — Neural Network Models

Three neural network architectures are defined here.

---

#### `class NoisyLinear(nn.Linear)` (Lines 9–30)

A special linear (fully connected) layer with **learned Gaussian noise** on its weights.

```
output = (W + σ_W ⊙ ε_W) × input + (b + σ_b ⊙ ε_b)
```
Where:
- `W, b` = regular learned weights and biases
- `σ_W, σ_b` = learned noise scale parameters (initialized to 0.017)
- `ε_W, ε_b` = random Gaussian noise (re-sampled every forward pass)

The network can *reduce* noise by learning `σ → 0`, effectively turning off exploration when it's confident. This is **Noisy Nets exploration**.

---

#### `class SimpleFFDQN(nn.Module)` (Lines 33–56)

**Feed-Forward Dueling DQN** — the simpler model.

Architecture:
```
Input (flat state vector, e.g., 32 values)
        ↓
   ┌─────────────────────────────┬────────────────────────────────┐
   │  Value Stream (fc_val)      │  Advantage Stream (fc_adv)     │
   │  Linear(32 → 512) + ReLU   │  Linear(32 → 512) + ReLU       │
   │  Linear(512 → 512) + ReLU  │  Linear(512 → 512) + ReLU      │
   │  Linear(512 → 1)           │  Linear(512 → 3) [3 actions]   │
   └─────────────────────────────┴────────────────────────────────┘
                   ↓                           ↓
            V(s)  (scalar)             A(s, a)  (3 values)
                        ↓ Q(s,a) = V(s) + A(s,a) - mean(A) ↓
                              Q-values for 3 actions
```

**`forward(x)`** (Lines 53–56):
```python
val = self.fc_val(x)              # shape: (batch, 1)
adv = self.fc_adv(x)              # shape: (batch, 3)
return val + (adv - adv.mean(dim=1, keepdim=True))
```
The subtraction `adv - mean(adv)` is the Dueling DQN normalization trick.

---

#### `class DQNConv1D(nn.Module)` (Lines 59–92)

**1D Convolutional Dueling DQN** — used for pattern recognition in bar sequences.

Architecture:
```
Input shape: (batch, channels, bars_count)   e.g., (batch, 5, 10)
        ↓
  Conv1d(channels→128, kernel=5)  + ReLU
  Conv1d(128→128, kernel=5)       + ReLU
        ↓ (flatten)
  [Same Dueling DQN head as SimpleFFDQN]
```

The convolution scans along the *time axis* — like a sliding window looking for patterns (e.g., three consecutive green candles, bearish engulfing, etc.).

**`_get_conv_out(shape)`** (Lines 84–86):
A clever trick: runs a zeros tensor through the conv layers to automatically calculate the output size, avoiding hardcoded math.

---

#### `class DQNConv1DLarge(nn.Module)` (Lines 95–141)

A deeper, more complex 1D-Conv network with:
- 6 convolutional layers (vs 2 in `DQNConv1D`)
- MaxPooling layers for downsampling
- Suitable for larger input windows

Not used in the main training scripts by default — available for advanced experimentation.

---

### 5.5 `lib/common.py` — Shared Training Utilities

Shared functions used by both training scripts.

---

#### `calc_values_of_states(states, net, device)` (Lines 17–25)

Evaluates the average **Q-value** across a set of sampled states. Used to monitor if the network is learning (Q-values should gradually increase as the agent learns better strategies).

Processes states in mini-batches of 64 to avoid memory overflow. Decorated with `@torch.no_grad()` to skip gradient tracking (faster, less memory).

---

#### `unpack_batch(batch)` (Lines 28–41)

Converts a list of `Experience` objects (from ptan) into separate numpy arrays:
```
batch → (states, actions, rewards, dones, last_states)
```
`dones` is a boolean array: `True` if the episode ended (no `last_state` exists).

---

#### `calc_loss(batch, net, tgt_net, gamma, device)` (Lines 44–59)

**The core DQN loss calculation** — implements Double DQN with Bellman target:

**Step by step**:
1. Unpack the batch into tensors on the target device.
2. Compute current Q-values: `net(states).gather(actions)` — picks the Q-value for the action that was actually taken.
3. Select best next action using *main* network: `net(next_states).max(1)[1]`
4. Evaluate that action using *target* network: `tgt_net(next_states).gather(next_actions)` — this is Double DQN.
5. Zero out terminal states: `next_state_values[done_mask] = 0.0`
6. Compute Bellman target: `expected = next_state_values * gamma + rewards`
7. Return MSE loss between current Q-values and Bellman targets.

---

#### `batch_generator(buffer, initial, batch_size)` (Lines 62–67)

A Python generator that:
1. First fills the replay buffer with `initial` (10,000) experiences
2. Then in a loop: adds 1 new experience, samples a batch of 32 → yields the batch

This feeds the training engine with an infinite stream of batches.

---

#### `setup_ignite(engine, exp_source, run_name, extra_metrics)` (Lines 70–109)

Sets up the **PyTorch Ignite** training framework with:
- Episode completion logging (reward, steps, time elapsed, FPS)
- **TensorBoard** logging (so you can visualize training curves with `tensorboard --logdir runs/`)
- Periodic metrics logging every 1,000 iterations

---

### 5.6 `lib/validation.py` — Model Validation Logic

#### Constants (Lines 7–12)
```python
METRICS = ('episode_reward', 'episode_steps', 'order_profits', 'order_steps')
```
The 4 metrics tracked during validation.

---

#### `validation_run(env, net, episodes=100, device="cpu", epsilon=0.02, comission=0.1)` (Lines 15–64)

Runs the trained model on the environment for 100 complete episodes and collects statistics.

**For each episode**:
- Resets the environment
- Runs until `done` — the agent picks actions using the network (with 2% random exploration)
- Tracks every trade: when a Buy is made, records the entry price; when Close is made, calculates profit
- Collects: `episode_reward`, `episode_steps`, `order_profits` (per-trade %, list), `order_steps` (how long each trade lasted)

At the end, returns the **mean** of each metric across all 100 episodes.

**Key metrics**:
| Metric           | What it tells you                                         |
|------------------|-----------------------------------------------------------|
| `episode_reward` | Average total % return per episode                       |
| `episode_steps`  | Average number of bars per episode                       |
| `order_profits`  | Average profit % per individual trade                    |
| `order_steps`    | Average number of bars each trade was held               |

---

### 5.7 `lib/__init__.py`

Empty file. Makes Python treat the `lib/` folder as a package, enabling `from lib import data, environ, ...`.

---

### 5.8 `train_model.py` — Training with Feed-Forward DQN

This is the main training script for the simpler `SimpleFFDQN` model.

#### Constants (Lines 16–33)
```python
SAVES_DIR = "saves/"          # Where to save trained models
STOCKS = "data/YNDX_160101_161231.csv"   # Training data (2016)
VAL_STOCKS = "data/YNDX_150101_151231.csv"  # Validation data (2015)

BATCH_SIZE = 32               # Mini-batch size for gradient updates
BARS_COUNT = 10               # State = last 10 bars
EPS_START = 1.0               # Start 100% random
EPS_FINAL = 0.1               # End 10% random
EPS_STEPS = 1_000_000         # Decay over 1M steps
GAMMA = 0.99                  # Future discount factor
REPLAY_SIZE = 100_000         # Max replay buffer size
REPLAY_INITIAL = 10_000       # Min buffer before training starts
REWARD_STEPS = 2              # N-step return (2 steps)
LEARNING_RATE = 0.0001        # Adam optimizer LR
STATES_TO_EVALUATE = 1000     # States sampled for Q-value monitoring
```

#### Setup (Lines 36–85)
1. Parses command-line args (`--cuda`, `--data`, `--year`, `--val`, `-r/--run`)
2. Creates `saves/simple-<run_name>/` directory
3. Loads training and validation data
4. Creates three environments:
   - `env` — training environment
   - `env_tst` — held-out test set (same data, different episodes)
   - `env_val` — separate 2015 validation data
5. Wraps `env` with `TimeLimit(max=1000 steps)` — forces episodes to end
6. Creates the neural network `net` and frozen copy `tgt_net`
7. Creates the epsilon-greedy selector and tracker
8. Creates the DQN agent, experience source, replay buffer, and Adam optimizer

#### `process_batch(engine, batch)` (Lines 87–105)
Called every iteration:
1. Zero gradients
2. Calculate Double DQN loss
3. Backpropagation
4. Update weights
5. Decay epsilon
6. (Once) sample 1000 states from the buffer for Q-value monitoring

#### Training Loop Events
- **Every 1,000 iterations**: sync target network; log average Q-values; save model if Q-value improved
- **Every 10,000 iterations**: run full validation on test + val sets; save model if validation reward improved

#### Running Training
```bash
python train_model.py -r my_run --cuda
```
Saves appear in `saves/simple-my_run/`.

---

### 5.9 `train_model_conv.py` — Training with 1D-Conv DQN

Nearly identical to `train_model.py` with **two key differences**:

1. Uses `state_1d=True` when creating the environment → returns `State1D` (2D array instead of flat vector)
2. Uses `DQNConv1D` model instead of `SimpleFFDQN`

Saves to `saves/conv-<run_name>/`.

```bash
python train_model_conv.py -r my_run_conv --cuda
```

---

### 5.10 `run_model.py` — Running a Trained Model

Used after training to **evaluate a saved model** on unseen data and visualize results.

#### Arguments (Lines 18–25)
```
-d / --data       Path to CSV file to run on
-m / --model      Path to saved .data model file
-b / --bars       Number of bars in state window (default: 50)
-n / --name       Label for output image
--commission      Commission % (default: 0.1)
--conv            Use Conv model instead of feed-forward
```

#### What it does (Lines 27–65)
1. Loads the price data and creates a non-random environment (always starts from bar 0)
2. Loads the correct model architecture (FF or Conv)
3. Loads the saved weights with `torch.load()`
4. Runs through the entire price history, taking one action per bar
5. Accumulates total reward at each step
6. Saves a **reward chart** as `rewards-<name>.png`

**Special settings for inference** (Line 28–29):
```python
reset_on_close=False     # Don't end episode on close (run whole history)
random_ofs_on_reset=False # Always start from bar 0
reward_on_close=False    # Track continuous reward (not just at close)
volumes=False            # No volume data (must match training config)
```

---

### 5.11 `tests/test_data.py` — Unit Tests for Data Module

Three unit tests using Python's `unittest` framework:

| Test                    | What it verifies                                             |
|-------------------------|--------------------------------------------------------------|
| `test_read_csv`         | CSV file loads successfully and returns a `Prices` object   |
| `test_prices_to_relative` | Relative conversion math is correct (e.g., High=3, Open=1 → rel_high=2.0) |
| `test_price_files`      | At least one CSV file found in the data directory           |

Run with:
```bash
python -m pytest tests/test_data.py
```

---

### 5.12 `tests/test_environ.py` — Unit Tests for Environment

Thorough tests for the `State` and `StocksEnv` classes.

| Test                 | What it verifies                                                                  |
|----------------------|-----------------------------------------------------------------------------------|
| `test_simple`        | Basic env reset + step works, reward is 0 for Skip action                       |
| `test_basic`         | State shape is correct for given bars_count and columns                          |
| `test_basic1d`       | State1D shape is correct and encode() returns the right shape                   |
| `test_reset`         | Close prices correctly advance through bars; done=True at last bar              |
| `test_reward`        | Profit reward is correctly calculated when holding a position                   |
| `test_comission`     | Commission is correctly subtracted from reward                                  |
| `test_final_reward`  | Reward is correctly calculated at position close (not per step)                 |

These tests serve as **a specification** of how the environment must behave — very useful for understanding the exact reward mechanics.

**Worked example from `test_reward`**:
```
Prices: Open=[1,2,3,1], High=[2,3,4,2], Low=[0,1,2,0], Close=[2,3,1,2]
Relative Close at bar 0: close/open = 2/1 = 2.0 → actual close = 1*(1+2) = 3... wait

Actually: actual_close = open * (1 + rel_close)
Bar 0: open=1.0, rel_close=2.0-1.0/1.0=1.0 → actual_close = 1*(1+1) = 2.0 ✓
Bar 1: open=2.0, rel_close=(3-2)/2=0.5 → actual_close = 2*(1+0.5) = 3.0 ✓

Step 1: Buy at 2.0 → move to bar 1 → close=3.0 → reward = 100*(3.0/2.0 - 1) = +50% ✓
Step 2: Skip      → move to bar 2 → close=1.0 → reward = 100*(1.0/3.0 - 1) ≈ -66.7% ✓
Step 3: Skip      → move to bar 3 → close=2.0 → reward = 100*(2.0/1.0 - 1) = +100% ✓
```

---

## 6. Key Hyperparameters Explained

| Parameter          | Value     | What it does & why this value                                         |
|--------------------|-----------|-----------------------------------------------------------------------|
| `BARS_COUNT`       | 10        | The agent sees the last 10 bars. More bars = more context but bigger state |
| `BATCH_SIZE`       | 32        | Samples 32 experiences per gradient update. Classic value for DQN    |
| `GAMMA`            | 0.99      | 99% discount — values rewards 100 steps away almost fully            |
| `EPS_START`        | 1.0       | Start fully random — explore the entire action space at first        |
| `EPS_FINAL`        | 0.1       | Keep 10% randomness forever — prevents total exploitation            |
| `EPS_STEPS`        | 1,000,000 | Takes 1M steps to decay epsilon — enough for thorough exploration    |
| `REPLAY_SIZE`      | 100,000   | Stores 100K past experiences to sample from                          |
| `REPLAY_INITIAL`   | 10,000    | Wait for 10K experiences before training (ensures diverse mini-batches) |
| `REWARD_STEPS`     | 2         | 2-step return — a small look-ahead to accelerate learning            |
| `LEARNING_RATE`    | 0.0001    | Small but stable: Adam optimizer with 1e-4                           |
| `STATES_TO_EVALUATE`| 1000    | Tracks Q-value growth on 1K random states across training            |

---

## 7. How to Run the Project

### Prerequisites
```bash
pip install torch numpy ptan gym pytorch-ignite tensorboard matplotlib
```

### Step 1: Unpack Data
On Linux/Mac: `bash data/unpack_data.sh`
On Windows: Manually extract `data/ch08-small-quotes.tgz` using 7-Zip.

### Step 2: Train the Feed-Forward Model
```bash
python train_model.py -r run01
```
- To use GPU: add `--cuda`
- Progress prints every episode; TensorBoard logs go in `runs/`

### Step 3: Train the Convolutional Model
```bash
python train_model_conv.py -r run01conv
```

### Step 4: Monitor Training
```bash
tensorboard --logdir runs/
```
Open `http://localhost:6006` in your browser.

### Step 5: Run Saved Model
```bash
python run_model.py -d data/YNDX_160101_161231.csv -m saves/simple-run01/val_reward-X.XXX.data -n test_run
```
This generates `rewards-test_run.png` showing cumulative reward over time.

### Step 6: Run Tests
```bash
python -m pytest tests/
```

---

## 8. Reading the Results

### During Training (Console Output)
```
Episode 42: reward=-3.0, steps=1000, speed=312.5 f/s, elapsed=0:00:08
1000: Best mean value updated -0.150 -> -0.140
10000: tst: {'episode_reward': -1.2, 'episode_steps': 850, 'order_profits': -0.5, 'order_steps': 120}
10000: val: {'episode_reward': -0.8, ...}
```

| Output               | Interpretation                                                              |
|----------------------|-----------------------------------------------------------------------------|
| `reward`             | Total reward in the last episode (negative is normal early in training)    |
| `speed`              | Frames per second (higher = faster training)                               |
| `Best mean value`    | Average Q-value improved → model is learning better strategies             |
| `order_profits`      | Average % profit per trade during validation                               |
| `Best validation reward updated` | A model checkpoint was saved 🎉                              |

### TensorBoard Metrics
- **episodes/reward**: Total reward per episode over time (should trend upward)
- **train/avg_loss**: DQN loss (should decrease then stabilize)
- **train/values_mean**: Predicted Q-values (should increase as agent learns)
- **validation/episode_reward**: Reward on held-out 2015 data (key metric!)

### Output Image from `run_model.py`
`rewards-<name>.png` shows cumulative reward (%) vs time step. A positive slope = profitable agent.

---

## 9. Glossary Quick Reference

| Term                    | Definition                                                                        |
|-------------------------|-----------------------------------------------------------------------------------|
| **OHLCV**               | Open High Low Close Volume — standard candlestick price data                    |
| **Bar**                 | One time period (minute, day) of OHLCV data                                     |
| **Position**            | Being "in the market" — holding shares                                           |
| **Commission**          | Fee paid to the broker per trade                                                 |
| **Episode**             | One complete trading session from start to end                                   |
| **RL**                  | Reinforcement Learning — learning by trial and reward                            |
| **DQN**                 | Deep Q-Network — neural network that learns Q-values                             |
| **Dueling DQN**         | DQN variant that separates state value (V) and action advantage (A)             |
| **Double DQN**          | Uses main network to select actions, target network to evaluate them            |
| **Q-value**             | Expected total future reward for taking an action in a state                    |
| **Bellman Equation**    | `Q(s,a) = r + γ × max Q(s', a')` — the update rule for Q-learning              |
| **Gamma (γ)**           | Discount factor — how much future rewards are valued vs immediate               |
| **Epsilon (ε)**         | Probability of taking a random action (exploration rate)                        |
| **Experience Replay**   | Store past (s, a, r, s') tuples and sample randomly for stable training         |
| **Target Network**      | Frozen copy of the main network, periodically synced, for stable training       |
| **N-step Return**       | Use rewards from N future steps when calculating the Bellman target             |
| **Noisy Nets**          | Add learnable noise to weights as an alternative to ε-greedy exploration        |
| **1D Convolution**      | Sliding window operation over time-series data to detect temporal patterns      |
| **PyTorch Ignite**      | Training loop framework with event hooks (used for periodic saving/logging)     |
| **ptan**                | PyTorch Agent Net library — provides DQN agent, replay buffer, etc.             |
| **TensorBoard**         | Visualization tool for training metrics (loss, reward, Q-values over time)      |
| **Validation**          | Evaluating the model on separate data not seen during training                  |
| **relative price**      | Price expressed as fraction of open: `(price - open) / open`                   |

---

*Document generated: April 2026 | Project: Stock Trading Using Reinforcement Learning*
