# Training Walkthrough — Stock Trading with Reinforcement Learning

> A step-by-step trace of how a single training iteration flows through every function,
> with exact tensor shapes and concrete numeric examples at every stage.

---

## Table of Contents

1. [High-Level Overview](#1-high-level-overview)
2. [Concrete Example Setup](#2-concrete-example-setup)
3. [Stage 1 — Raw Data Loading (`data.py`)](#3-stage-1--raw-data-loading-datapy)
4. [Stage 2 — State Encoding (`environ.py → State.encode`)](#4-stage-2--state-encoding-environpy--stateencode)
5. [Stage 3 — Experience Collection (ptan ExperienceSource)](#5-stage-3--experience-collection-ptan-experiencesource)
6. [Stage 4 — Replay Buffer Sample (`common.batch_generator`)](#6-stage-4--replay-buffer-sample-commonbatch_generator)
7. [Stage 5 — Unpacking the Batch (`common.unpack_batch`)](#7-stage-5--unpacking-the-batch-commonunpack_batch)
8. [Stage 6 — Forward Pass Through `SimpleFFDQN`](#8-stage-6--forward-pass-through-simpleffdqn)
9. [Stage 7 — Loss Calculation (`common.calc_loss`)](#9-stage-7--loss-calculation-commoncalc_loss)
10. [Stage 8 — Backward Pass & Optimiser Step](#10-stage-8--backward-pass--optimiser-step)
11. [Stage 9 — Periodic Events (sync, validate, save)](#11-stage-9--periodic-events-sync-validate-save)
12. [Complete Dimension Flow Summary](#12-complete-dimension-flow-summary)

---

## 1. High-Level Overview

```
CSV File
   │
   ▼
data.load_relative()          ← absolute prices → relative prices
   │
   ▼
StocksEnv (gym.Env)           ← wraps raw prices into an RL environment
   │
   ▼
ptan.ExperienceSourceFirstLast ← agent interacts with env, collects (s, a, r, s') tuples
   │
   ▼
ExperienceReplayBuffer         ← stores up to 100,000 transitions
   │
   ▼
batch_generator()              ← samples a mini-batch of 32 transitions
   │
   ▼
unpack_batch()                 ← separates fields into numpy arrays
   │
   ▼
calc_loss()    ──► SimpleFFDQN (online net)   ← Q(s, a)
               ──► SimpleFFDQN (target net)   ← Q(s', a*) — Double DQN
               ──► MSE loss
   │
   ▼
loss.backward() + optimizer.step()            ← update online net weights
```

---

## 2. Concrete Example Setup

Throughout this document we use:

| Parameter        | Value                         |
|------------------|-------------------------------|
| `BARS_COUNT`     | 10                            |
| `volumes`        | False (default in `environ`)  |
| `BATCH_SIZE`     | 32                            |
| `REWARD_STEPS`   | 2 (n-step returns)            |
| `GAMMA`          | 0.99                          |
| `obs_len`        | **32** (calculated below)     |
| `actions_n`      | 3 (Skip=0, Buy=1, Close=2)    |

**Why `obs_len = 32`?**

From `State.shape` property (`volumes=False`):
```
shape = (3 * bars_count + 1 + 1,)
      = (3 * 10  +  1  +  1,)
      = (32,)
```

The 32 values are:
- `high[0..9]`    — 10 relative high prices
- `low[0..9]`     — 10 relative low prices
- `close[0..9]`   — 10 relative close prices
- `have_position` — 1 flag (0.0 or 1.0)
- `rel_profit`    — 1 float (unrealised profit if holding, else 0.0)

---

## 3. Stage 1 — Raw Data Loading (`data.py`)

### 3.1 `read_csv(file_name)`

Reads `data/YNDX_160101_161231.csv`. Each row of the CSV has columns:
`<OPEN>, <HIGH>, <LOW>, <CLOSE>, <VOL>`

**Output — `Prices` namedtuple:**

```
Prices(
  open  = np.array([...], dtype=float32),  # shape: (N,)  e.g. N=247 trading days
  high  = np.array([...], dtype=float32),  # shape: (N,)
  low   = np.array([...], dtype=float32),  # shape: (N,)
  close = np.array([...], dtype=float32),  # shape: (N,)
  volume= np.array([...], dtype=float32),  # shape: (N,)
)
```

### 3.2 `prices_to_relative(prices)` → called by `load_relative()`

Converts absolute OHLC to **relative values with respect to the bar's own open price**:

```python
rh = (high  - open) / open   # e.g. open=100, high=102  → rh =  0.020
rl = (low   - open) / open   # e.g. open=100, low=99    → rl = -0.010
rc = (close - open) / open   # e.g. open=100, close=101 → rc =  0.010
```

**Concrete numeric example for one bar:**

| Field | Absolute | Formula                  | Relative |
|-------|----------|--------------------------|----------|
| open  | 100.00   | kept as-is               | 100.00   |
| high  | 102.00   | (102-100)/100            | +0.0200  |
| low   | 99.00    | (99-100)/100             | -0.0100  |
| close | 101.00   | (101-100)/100            | +0.0100  |

**Output shape (unchanged):**
```
Prices.high  : (N,)  float32
Prices.low   : (N,)  float32
Prices.close : (N,)  float32
Prices.open  : (N,)  float32  ← still absolute, used to decode real price later
Prices.volume: (N,)  float32
```

---

## 4. Stage 2 — State Encoding (`environ.py → State.encode`)

Called every time `env.reset()` or `env.step()` is invoked.

`offset` = current bar index (e.g. 42). We look back `bars_count=10` bars.

### 4.1 Loop over `bar_idx` in `range(-9, 1)` → bars 33..42

```python
res = np.ndarray(shape=(32,), dtype=np.float32)
```

The encoding fills positions 0–29 in this order:

```
Index  | Source
-------|-------------------------------------------------------
 0     | prices.high[33]   ← oldest bar's relative high
 1     | prices.low[33]
 2     | prices.close[33]
 3     | prices.high[34]
 4     | prices.low[34]
 5     | prices.close[34]
 ...
27     | prices.high[42]   ← most recent bar's relative high
28     | prices.low[42]
29     | prices.close[42]
30     | 0.0               ← have_position flag (not holding)
31     | 0.0               ← rel_profit (0 since not holding)
```

**Concrete encoded state vector (showing 3 bars for brevity + last 2 fields):**

```python
state = [
  # bar 33 (oldest)
   0.0200,  # high rel
  -0.0100,  # low  rel
   0.0100,  # close rel
  # bar 34
   0.0150, -0.0080,  0.0050,
  # bar 35
   0.0300, -0.0050,  0.0200,
  # ... 7 more bars ...
  # bar 42 (most recent)
   0.0180, -0.0120,  0.0060,
  # position fields
   0.0,    # have_position = False
   0.0,    # rel_profit = 0
]
# shape: (32,)   dtype: float32
```

---

## 5. Stage 3 — Experience Collection (ptan ExperienceSource)

### 5.1 `ptan.agent.DQNAgent`

Receives a state, runs it through the network, and picks an action.

```
Input state:  shape (32,)  float32
                   ↓
torch.tensor([state])  →  shape (1, 32)   ← batch dimension added by ptan
                   ↓
SimpleFFDQN.forward()
                   ↓
Q-values:      shape (1, 3)   ← one value per action {Skip, Buy, Close}
                   ↓
EpsilonGreedyActionSelector
  → With prob ε : random action index  ∈ {0, 1, 2}
  → With prob 1-ε: argmax of Q-values  ∈ {0, 1, 2}
```

### 5.2 `ptan.experience.ExperienceSourceFirstLast`

With `REWARD_STEPS=2` this collects **2-step look-ahead transitions**:

```
Step t:   action a_t in state s_t  → reward r_t, next state s_{t+1}
Step t+1: action a_{t+1} in s_{t+1} → reward r_{t+1}, next state s_{t+2}

Result stored:
  exp.state      = s_t           shape (32,)
  exp.action     = a_t           int
  exp.reward     = r_t + γ·r_{t+1}   float  (n-step combined reward)
  exp.last_state = s_{t+2}       shape (32,)  or None if episode ended
```

**Concrete reward example:**

```
r_t   = -0.1   (commission paid on Buy)
r_{t+1} = +0.5 (unrealised daily gain)

n_step_reward = -0.1 + 0.99 * 0.5 = -0.1 + 0.495 = +0.395
```

### 5.3 `ExperienceReplayBuffer`

Stores up to `REPLAY_SIZE = 100,000` experience tuples. Once full, oldest are discarded (FIFO). Training begins only after `REPLAY_INITIAL = 10,000` transitions are collected.

---

## 6. Stage 4 — Replay Buffer Sample (`common.batch_generator`)

```python
def batch_generator(buffer, initial=10000, batch_size=32):
    buffer.populate(initial)     # collect 10,000 transitions before training starts
    while True:
        buffer.populate(1)       # collect 1 new transition per training step
        yield buffer.sample(32)  # sample 32 random transitions
```

**Output of `buffer.sample(32)`:**

```
List of 32 Experience objects, each with:
  .state       np.array  shape (32,)
  .action      int       ∈ {0, 1, 2}
  .reward      float32
  .last_state  np.array  shape (32,)  or None
```

---

## 7. Stage 5 — Unpacking the Batch (`common.unpack_batch`)

```python
def unpack_batch(batch):   # batch = list of 32 Experience objects
    states, actions, rewards, dones, last_states = [], [], [], [], []
    for exp in batch:
        ...
    return (
        np.array(states),      # shape: (32, 32)   float32  ← 32 samples × 32 obs
        np.array(actions),     # shape: (32,)       int64
        np.array(rewards),     # shape: (32,)       float32
        np.array(dones),       # shape: (32,)       uint8    (1 = terminal)
        np.array(last_states), # shape: (32, 32)   float32
    )
```

**Important:** if `exp.last_state is None` (episode ended), the corresponding
`last_states[i]` is filled with `exp.state` (the current state) as a placeholder,
but it will be zeroed out via `done_mask` in `calc_loss`.

---

## 8. Stage 6 — Forward Pass Through `SimpleFFDQN`

### 8.1 Architecture

```
Input: (B, 32)
    │
    ├─── fc_val ───────────────────────────────────────────────────────┐
    │    Linear(32→512)  → ReLU → Linear(512→512) → ReLU → Linear(512→1)   │
    │    Output: (B, 1)                                                │
    │                                                                  │
    └─── fc_adv ───────────────────────────────────────────────────────┘
         Linear(32→512)  → ReLU → Linear(512→512) → ReLU → Linear(512→3)
         Output: (B, 3)

Dueling combination:
    Q(s,a) = V(s) + A(s,a) − mean_a[A(s,a)]
           = (B,1) + (B,3) − (B,1)
           = (B, 3)
```

### 8.2 Tensor dimensions at each linear layer

| Layer               | Input Shape | Output Shape |
|---------------------|-------------|--------------|
| `fc_val` Linear 1   | (32, 32)    | (32, 512)    |
| `fc_val` ReLU       | (32, 512)   | (32, 512)    |
| `fc_val` Linear 2   | (32, 512)   | (32, 512)    |
| `fc_val` ReLU       | (32, 512)   | (32, 512)    |
| `fc_val` Linear 3   | (32, 512)   | (32, 1)      |
| `fc_adv` Linear 1   | (32, 32)    | (32, 512)    |
| `fc_adv` ReLU       | (32, 512)   | (32, 512)    |
| `fc_adv` Linear 2   | (32, 512)   | (32, 512)    |
| `fc_adv` ReLU       | (32, 512)   | (32, 512)    |
| `fc_adv` Linear 3   | (32, 512)   | (32, 3)      |
| **Final Q output**  | —           | **(32, 3)** |

### 8.3 Dueling head — concrete numbers

```
val  = [[2.1],  [1.8],  ... ]   shape: (32, 1)
adv  = [[0.3, -0.1, 0.5],
        [0.2,  0.4,-0.3], ...]   shape: (32, 3)

mean_adv = adv.mean(dim=1, keepdim=True)
         = [[(0.3-0.1+0.5)/3], ...]
         = [[0.233], ...]         shape: (32, 1)

Q = val + (adv - mean_adv)
  = 2.1 + [0.3-0.233, -0.1-0.233, 0.5-0.233]
  = 2.1 + [0.067, -0.333, 0.267]
  = [2.167, 1.767, 2.367]         ← Q-values for {Skip, Buy, Close}
```

---

## 9. Stage 7 — Loss Calculation (`common.calc_loss`)

This implements **Double DQN** with an n-step return target.

```python
def calc_loss(batch, net, tgt_net, gamma, device):
    states, actions, rewards, dones, next_states = unpack_batch(batch)
```

### Step-by-step with shapes:

#### Step 1 — Convert to tensors

```python
states_v      = torch.tensor(states)       # (32, 32)  float32
next_states_v = torch.tensor(next_states)  # (32, 32)  float32
actions_v     = torch.tensor(actions)      # (32,)     int64
rewards_v     = torch.tensor(rewards)      # (32,)     float32
done_mask     = torch.BoolTensor(dones)    # (32,)     bool
```

#### Step 2 — Q(s, a) from online net

```python
net(states_v)                       # → (32, 3)
.gather(1, actions_v.unsqueeze(-1)) # actions_v.unsqueeze(-1) → (32, 1)
                                    # gather picks Q for the taken action
                                    # → (32, 1)
.squeeze(-1)                        # → (32,)

# state_action_values: shape (32,)
# e.g. [2.367, 1.767, 2.167, ...]  ← Q-value for the action actually taken
```

**Concrete example (sample 0):**  
Action taken = 2 (Close)  
Q-values from net = [2.167, 1.767, 2.367]  
`state_action_values[0]` = 2.367

#### Step 3 — Best action for s' from online net (Double DQN)

```python
next_state_actions = net(next_states_v).max(1)[1]
# net(next_states_v) → (32, 3)
# .max(1)            → (values=(32,), indices=(32,))
# [1]                → (32,)   ← index of best action per sample
```

This is the **Double DQN** trick: the **online net** picks which action is best,
but the **target net** evaluates how good that action is.  
This decouples action selection from evaluation and reduces overestimation.

#### Step 4 — Q(s', a*) from target net

```python
tgt_net(next_states_v)                            # → (32, 3)
.gather(1, next_state_actions.unsqueeze(-1))       # → (32, 1)
.squeeze(-1)                                       # → (32,)

# next_state_values: shape (32,)
```

#### Step 5 — Zero out terminal states

```python
next_state_values[done_mask] = 0.0
# For any transition that ended the episode, the "future" has no value.
```

#### Step 6 — Bellman target (n-step)

```python
# gamma here is already γ^REWARD_STEPS = 0.99^2 = 0.9801
expected_state_action_values = next_state_values.detach() * gamma + rewards_v
# shape: (32,)
```

**Concrete numeric example (sample 0):**

```
n_step_reward          = +0.395    (computed at experience collection)
next_state_value       = +2.100    (from target net for s_{t+2})
gamma (=γ²)            = 0.9801

target = 2.100 * 0.9801 + 0.395
       = 2.058  + 0.395
       = 2.453

prediction             = 2.367     (from online net for s_t, action=Close)

squared_error          = (2.367 - 2.453)² = 0.0074
```

#### Step 7 — MSE Loss

```python
loss = nn.MSELoss()(state_action_values, expected_state_action_values)
# Both tensors: shape (32,)
# Returns: scalar  e.g. 0.042
```

---

## 10. Stage 8 — Backward Pass & Optimiser Step

```python
optimizer.zero_grad()    # clear accumulated gradients
loss_v.backward()        # compute ∂loss/∂θ for every parameter in online net
optimizer.step()         # Adam update:  θ ← θ - lr * m̂/√v̂  (lr=0.0001)
eps_tracker.frame(iter)  # decay ε linearly from 1.0 → 0.1 over 1M steps
```

**What gets updated:** Only `net` (the online network). `tgt_net` is frozen and
only synced manually every 1,000 iterations.

---

## 11. Stage 9 — Periodic Events (sync, validate, save)

### Every 1,000 iterations (`ITERS_1000_COMPLETED`)

```python
tgt_net.sync()
# Copies all weights: tgt_net.θ ← net.θ  (hard update, not soft/polyak)

mean_val = calc_values_of_states(eval_states, net)
# eval_states: (1000, 32)   ← 1,000 random states sampled once, fixed for comparison
#   ↓
# split into batches of 64:
#   torch.tensor(batch) → (64, 32)
#   net(states_v)       → (64, 3)
#   .max(1)[0]          → (64,)   best Q-value per state
#   .mean()             → scalar
# Returns: mean of all batch means  → scalar float
```

If `mean_val` is a new best → model is saved to `saves/simple-<run>/mean_value-X.XXX.data`.

### Every 10,000 iterations (`ITERS_10000_COMPLETED`)

```python
validation_run(env_tst, net)   # run 100 episodes on training data  (test split)
validation_run(env_val, net)   # run 100 episodes on held-out validation year
```

Inside `validation_run`:

```
for each episode:
    obs = env.reset()           # shape (32,)
    while not done:
        obs_v = tensor([obs])   # shape (1, 32)
        out_v = net(obs_v)      # shape (1, 3)
        action = out_v.max(dim=1)[1].item()   # scalar int
        obs, reward, done, _ = env.step(action)
```

Metrics recorded: `episode_reward`, `episode_steps`, `order_profits`, `order_steps`.

If `episode_reward` is a new best → model saved to `saves/simple-<run>/val_reward-X.XXX.data`.

---

## 12. Complete Dimension Flow Summary

```
RAW CSV
  open/high/low/close/volume: (N,)   float32   N≈247 bars

AFTER prices_to_relative()
  high/low/close: (N,)   float32   values ≈ ±0.05  (relative to open)
  open/volume   : (N,)   float32   kept as-is

STATE ENCODING (State.encode)
  res:  (32,)   float32
  └── 30 values: [h,l,c] × 10 bars   ← relative prices
  └──  2 values: have_position, rel_profit

AGENT INPUT (single step)
  tensor:  (1, 32)   float32

REPLAY BUFFER SAMPLE
  batch list → 32 Experience objects

UNPACK BATCH
  states:       (32, 32)   float32
  actions:      (32,)      int64
  rewards:      (32,)      float32
  dones:        (32,)      uint8
  next_states:  (32, 32)   float32

NETWORK FORWARD (SimpleFFDQN)
  Input:         (32, 32)
  fc_val Layer1: (32, 512)
  fc_val Layer2: (32, 512)
  val output:    (32, 1)
  fc_adv Layer1: (32, 512)
  fc_adv Layer2: (32, 512)
  adv output:    (32, 3)
  Q output:      (32, 3)   ← Dueling combination

LOSS CALC
  state_action_values:          (32,)   ← Q for taken actions
  next_state_actions:           (32,)   ← best action index from online net
  next_state_values (tgt_net):  (32,)
  expected_state_action_values: (32,)   ← Bellman targets
  MSELoss:                      scalar  ← e.g. 0.042

GRADIENT FLOW
  loss.backward() → gradients in all Linear weight tensors of net
  optimizer.step() → weights updated in-place

EVAL STATES (calc_values_of_states)
  eval_states:    (1000, 32)
  per-batch:      (64, 32)  → net → (64, 3) → max → (64,) → mean → scalar
  final output:   scalar float  (mean best Q over 1000 states)
```

---

## Appendix — Key Hyperparameters Reference

| Hyperparameter     | Value     | Effect                                              |
|--------------------|-----------|-----------------------------------------------------|
| `BARS_COUNT`       | 10        | History window; determines `obs_len = 32`           |
| `BATCH_SIZE`       | 32        | Samples per gradient update                         |
| `EPS_START`        | 1.0       | Random exploration at start                         |
| `EPS_FINAL`        | 0.1       | Minimum exploration rate                            |
| `EPS_STEPS`        | 1,000,000 | Frames over which ε decays linearly                 |
| `GAMMA`            | 0.99      | Discount per step; `γ²=0.9801` used in loss         |
| `REWARD_STEPS`     | 2         | n-step look-ahead for richer return estimates       |
| `REPLAY_SIZE`      | 100,000   | Buffer capacity; prevents catastrophic forgetting   |
| `REPLAY_INITIAL`   | 10,000    | Warm-up transitions before training starts          |
| `LEARNING_RATE`    | 0.0001    | Adam optimiser step size                            |
| `STATES_TO_EVALUATE`| 1,000   | Fixed probe states for tracking Q-value progress    |

---

*Generated for `train_model.py` using `SimpleFFDQN` with `BARS_COUNT=10`, `volumes=False`.*
