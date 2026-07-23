# Data Transformation Guide — Conv1D Training Pipeline

This document traces **every single data manipulation**, line by line, in the order data flows through the codebase during `train_model_conv.py` execution.

> Settings used throughout: `BARS_COUNT = 20`, `volumes = True`, `state_1d = True`, `BATCH_SIZE = 32`

---

## Phase 1: Loading Raw CSV → `data.read_csv()`

**File:** `lib/data.py`, Lines 11–53

```python
h = next(reader)
```
Reads the header row. Example: `['<DATE>', '<TIME>', '<OPEN>', '<HIGH>', '<LOW>', '<CLOSE>', '<VOL>']`

```python
indices = [h.index(s) for s in ('<OPEN>', '<HIGH>', '<LOW>', '<CLOSE>', '<VOL>')]
```
Finds column positions. Example: `[2, 3, 4, 5, 6]`

```python
vals = list(map(float, [row[idx] for idx in indices]))
```
Extracts one row as floats. Example: `[1802.0, 1810.5, 1799.0, 1807.0, 12500.0]`

```python
if filter_data and all(map(lambda v: abs(v-vals[0]) < 1e-8, vals[:-1])):
    continue
```
**Filters out "dead" bars** where open == high == low == close (no price movement). Volume is excluded from the check.

```python
if fix_open_price and prev_vals is not None:
    if abs(po - ppc) > 1e-8:
        po = ppc           # force current open = previous close
        pl = min(pl, po)   # adjust low if needed
        ph = max(ph, po)   # adjust high if needed
```
**Fixes gaps** between bars (not used by default, `fix_open_price=False`).

```python
return Prices(open=np.array(o, dtype=np.float32),
              high=np.array(h, dtype=np.float32),
              low=np.array(l, dtype=np.float32),
              close=np.array(c, dtype=np.float32),
              volume=np.array(v, dtype=np.float32))
```
**Output:** A `Prices` namedtuple with 5 numpy arrays, each shape `(N,)` where N = number of valid bars.

Example (3 bars):
```
open:   [1802.0, 1807.0, 1812.0]
high:   [1810.5, 1815.0, 1820.0]
low:    [1799.0, 1804.0, 1808.0]
close:  [1807.0, 1812.0, 1818.0]
volume: [12500,  15000,  11000 ]
```

---

## Phase 2: Absolute → Relative Prices → `data.prices_to_relative()`

**File:** `lib/data.py`, Lines 56–66

```python
rh = (prices.high - prices.open) / prices.open
```
Each bar's high becomes a **fraction above open**. Example: `(1810.5 - 1802.0) / 1802.0 = 0.00472`

```python
rl = (prices.low - prices.open) / prices.open
```
Each bar's low becomes a **fraction below open**. Example: `(1799.0 - 1802.0) / 1802.0 = -0.00166`

```python
rc = (prices.close - prices.open) / prices.open
```
Each bar's close becomes a **fraction from open**. Example: `(1807.0 - 1802.0) / 1802.0 = 0.00277`

```python
return Prices(open=prices.open, high=rh, low=rl, close=rc, volume=prices.volume)
```
**Output:** Same `Prices` namedtuple, but now:
- `open` → **unchanged** (absolute prices kept for later reward calculations)
- `high`, `low`, `close` → **relative fractions** (small decimals near 0)
- `volume` → **unchanged** (raw volume counts)

Example (3 bars):
```
open:   [1802.0,  1807.0,  1812.0]    ← absolute (unchanged)
high:   [0.00472, 0.00443, 0.00442]   ← relative
low:    [-0.00166,-0.00166,-0.00221]   ← relative
close:  [0.00277, 0.00277, 0.00331]   ← relative
volume: [12500,   15000,   11000  ]   ← absolute (unchanged)
```

---

## Phase 3: `data.load_relative()` — Convenience Wrapper

**File:** `lib/data.py`, Lines 69–70

```python
def load_relative(csv_file):
    return prices_to_relative(read_csv(csv_file))
```
Simply chains Phase 1 → Phase 2. Called in `train_model_conv.py`:
```python
stock_data = {"YNDX": data.load_relative(data_path)}
```
**Output:** A dict `{"YNDX": Prices(...)}` with relative prices.

---

## Phase 4: Environment Creation → `StocksEnv.__init__()`

**File:** `lib/environ.py`, Lines 149–173

```python
env = environ.StocksEnv(stock_data, bars_count=BARS_COUNT, state_1d=True, volumes=True)
```

```python
self._prices = prices  # stores {"YNDX": Prices(...)}
```
Stores the relative prices dict.

```python
self._state = State1D(bars_count=20, commission=0.1, reset_on_close=True,
                      reward_on_close=False, volumes=True)
```
Creates a `State1D` object (not `State`) because `state_1d=True`.

```python
self.action_space = gym.spaces.Discrete(n=3)  # Skip=0, Buy=1, Close=2
```

```python
self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf,
                                         shape=(6, 20), dtype=np.float32)
```
**Shape `(6, 20)`** because `volumes=True`: 6 channels × 20 bars.
The 6 channels are: `[high, low, close, volume, position_flag, rel_profit]`

---

## Phase 5: Episode Reset → `StocksEnv.reset()`

**File:** `lib/environ.py`, Lines 175–189

```python
self._instrument = instruments[self.np_random.integers(len(instruments))]
```
Picks a random stock (here only "YNDX").

```python
prices = self._prices[self._instrument]
```
Gets the relative `Prices` namedtuple for "YNDX".

```python
offset = int(self.np_random.integers(bars, prices.high.shape[0] - bars * 10 + bars))
```
Picks a **random starting offset** within the data, ensuring at least 20 bars of lookback history exist.

```python
self._state.reset(prices, offset)
```
Sets `have_position = False`, `open_price = 0.0`, stores prices and offset.

```python
obs = self._state.encode()
```
**This is the key call** — converts state into the observation tensor. See Phase 6.

```python
return obs, {}
```
**Output:** `obs` with shape `(6, 20)`.

---

## Phase 6: State Encoding → `State1D.encode()`

**File:** `lib/environ.py`, Lines 131–146

This is where the observation tensor is built. With `volumes=True`, shape = `(6, 20)`.

```python
res = np.zeros(shape=(6, 20), dtype=np.float32)
```
Creates a zero-filled `(6, 20)` array.

```python
start = self._offset - (self.bars_count - 1)   # e.g. offset=25: start=6
stop = self._offset + 1                         # e.g. stop=26
```
Defines a 20-bar window: indices `[6, 7, 8, ..., 25]`.

```python
res[0] = self._prices.high[start:stop]    # row 0: relative highs for 20 bars
res[1] = self._prices.low[start:stop]     # row 1: relative lows for 20 bars
res[2] = self._prices.close[start:stop]   # row 2: relative closes for 20 bars
res[3] = self._prices.volume[start:stop]  # row 3: raw volumes for 20 bars
```

```python
if self.have_position:
    res[4] = 1.0                                        # row 4: all 1.0 (position flag)
    res[5] = self._cur_close() / self.open_price - 1.0  # row 5: all same profit value
```
If no position: rows 4 and 5 stay all zeros.

**Output example** (simplified, 5 bars shown instead of 20):
```
Channel 0 (rel_high):   [ 0.0047,  0.0044,  0.0044,  0.0039,  0.0051]
Channel 1 (rel_low):    [-0.0017, -0.0017, -0.0022, -0.0011, -0.0014]
Channel 2 (rel_close):  [ 0.0028,  0.0028,  0.0033,  0.0022,  0.0039]
Channel 3 (volume):     [12500,   15000,   11000,   13200,   14800  ]
Channel 4 (has_pos):    [ 0.0,     0.0,     0.0,     0.0,     0.0   ]
Channel 5 (rel_profit): [ 0.0,     0.0,     0.0,     0.0,     0.0   ]
```

> Shape: `(6, 20)` — ready for Conv1D input.

---

## Phase 7: Stepping the Environment → `State.step()` & `State._cur_close()`

**File:** `lib/environ.py`, Lines 78–117

### Reconstructing the real close price:
```python
def _cur_close(self):
    open = self._prices.open[self._offset]       # absolute open, e.g. 1802.0
    rel_close = self._prices.close[self._offset]  # relative close, e.g. 0.00277
    return open * (1.0 + rel_close)               # = 1802.0 * 1.00277 = 1807.0
```
**Reverses the relative encoding** back to an absolute close price for reward calculation.

### Step logic (with `reward_on_close=False`, which is the default):
```python
close = self._cur_close()  # absolute close before step

if action == Actions.Buy and not self.have_position:
    self.have_position = True
    self.open_price = close          # record buy price
    reward -= self.commission_perc   # reward -= 0.1

elif action == Actions.Close and self.have_position:
    reward -= self.commission_perc   # reward -= 0.1
    # reward_on_close is False, so NO profit added here
    self.have_position = False
    self.open_price = 0.0

self._offset += 1       # advance to next bar
prev_close = close
close = self._cur_close()  # new bar's close

if self.have_position and not self.reward_on_close:
    reward += 100.0 * (close / prev_close - 1.0)
    # e.g. 100.0 * (1812.0 / 1807.0 - 1.0) = 100.0 * 0.00277 = 0.277
```
**Reward = percentage change between consecutive closes × 100**, given every bar while holding a position. Commission of 0.1 is charged on Buy and Close actions.

```python
done |= self._offset >= self._prices.close.shape[0] - 1
```
Episode ends when we run out of price data.

After step, `encode()` is called again (Phase 6) to produce the new observation.

---

## Phase 8: Experience Collection → PTAN `ExperienceSourceFirstLast`

**File:** `train_model_conv.py`, Lines 71–78

```python
selector = ptan.actions.EpsilonGreedyActionSelector(EPS_START)
agent = ptan.agent.DQNAgent(net, selector, device=device)
exp_source = ptan.experience.ExperienceSourceFirstLast(
    env, agent, GAMMA, steps_count=REWARD_STEPS)
buffer = ptan.experience.ExperienceReplayBuffer(exp_source, REPLAY_SIZE)
```

The agent interacts with the environment. PTAN collects **2-step transitions** (`REWARD_STEPS=2`) as `Experience` namedtuples:

```
Experience(
    state:      np.array shape (6, 20),     # observation at time t
    action:     int (0, 1, or 2),           # action taken
    reward:     float,                       # r_t + γ * r_{t+1}  (2-step cumulative)
    last_state: np.array shape (6, 20) or None  # observation at t+2 (None if terminal)
)
```

These are stored in a replay buffer of size 100,000.

---

## Phase 9: Batch Sampling → `common.batch_generator()`

**File:** `lib/common.py`, Lines 62–67

```python
buffer.populate(initial)   # collect first 10,000 experiences
while True:
    buffer.populate(1)     # add 1 new experience each iteration
    yield buffer.sample(batch_size)  # sample 32 random experiences
```

**Output:** A list of 32 `Experience` objects, randomly sampled from the buffer.

---

## Phase 10: Unpacking the Batch → `common.unpack_batch()`

**File:** `lib/common.py`, Lines 28–41

```python
for exp in batch:
    state = np.asarray(exp.state)       # shape (6, 20)
    states.append(state)
    actions.append(exp.action)          # int
    rewards.append(exp.reward)          # float
    dones.append(exp.last_state is None)  # bool
    if exp.last_state is None:
        last_states.append(state)       # placeholder (will be masked)
    else:
        last_states.append(np.asarray(exp.last_state))  # shape (6, 20)
```

```python
return (np.asarray(states),        # shape (32, 6, 20)
        np.array(actions),          # shape (32,)  dtype int
        np.array(rewards, dtype=np.float32),  # shape (32,)
        np.array(dones, dtype=np.uint8),      # shape (32,)  0 or 1
        np.asarray(last_states))    # shape (32, 6, 20)
```

---

## Phase 11: Loss Computation → `common.calc_loss()` (Double DQN)

**File:** `lib/common.py`, Lines 44–59

### 11a. Convert to tensors
```python
states_v = torch.tensor(states).to(device)         # shape (32, 6, 20), float32
next_states_v = torch.tensor(next_states).to(device) # shape (32, 6, 20), float32
actions_v = torch.tensor(actions).to(device)        # shape (32,), int64
rewards_v = torch.tensor(rewards).to(device)        # shape (32,), float32
done_mask = torch.BoolTensor(dones).to(device)      # shape (32,), bool
```

### 11b. Get Q-values for actions taken
```python
net(states_v)
```
Passes `(32, 6, 20)` through DQNConv1D → output shape `(32, 3)` (Q-value per action).

```python
actions_v.unsqueeze(-1)
```
`(32,)` → `(32, 1)` — adds a dimension for `gather`.

```python
net(states_v).gather(1, actions_v.unsqueeze(-1))
```
Picks the Q-value at the column matching the taken action → shape `(32, 1)`.

```python
.squeeze(-1)
```
`(32, 1)` → `(32,)` — removes the extra dimension.

**Result: `state_action_values`** — shape `(32,)`, the Q-value the network currently predicts for each (state, action) pair.

### 11c. Double DQN: Select best next actions with primary net
```python
net(next_states_v).max(1)[1]
```
- `net(next_states_v)` → shape `(32, 3)`
- `.max(1)` → returns `(values, indices)` along action dimension
- `[1]` → takes the indices → shape `(32,)` — the action with highest Q-value

**Result: `next_state_actions`** — shape `(32,)`, which action the primary net thinks is best in each next state.

### 11d. Double DQN: Evaluate those actions with target net
```python
tgt_net(next_states_v)
```
Target net predicts Q-values → shape `(32, 3)`.

```python
.gather(1, next_state_actions.unsqueeze(-1)).squeeze(-1)
```
Same gather-squeeze pattern: picks the Q-value for the action chosen in 11c → shape `(32,)`.

**Result: `next_state_values`** — shape `(32,)`.

### 11e. Mask terminal states
```python
next_state_values[done_mask] = 0.0
```
Where `done_mask` is `True`, future value is set to 0 (no future after episode ends).

### 11f. Bellman target
```python
expected_state_action_values = next_state_values.detach() * gamma + rewards_v
```
- `gamma` = `0.99^2 = 0.9801` (because `REWARD_STEPS=2`, and `gamma=GAMMA**REWARD_STEPS` is passed)
- `.detach()` stops gradients flowing into the target net
- **Formula:** `Y = r + γ² · Q_target(s', argmax_a Q(s', a))`
- **Result:** shape `(32,)` — the "correct" Q-values to train toward

### 11g. MSE Loss
```python
nn.MSELoss()(state_action_values, expected_state_action_values)
```
- **Formula:** `Loss = (1/32) × Σ (Q_predicted - Y_target)²`
- **Output:** single scalar tensor — this is backpropagated

---

## Phase 12: Inside the Neural Network → `DQNConv1D.forward()`

**File:** `lib/models.py`, Lines 59–92

Input: `x` with shape `(32, 6, 20)` — batch of 32, 6 channels, 20 time steps.

### Conv layers:
```python
nn.Conv1d(6, 128, 5)   # 6 input channels → 128 filters, kernel size 5
```
- Output: `(32, 128, 16)` — each filter slides over 20 positions with kernel 5 → 20-5+1 = 16 positions

```python
nn.ReLU()
```
- Output: `(32, 128, 16)` — negative values become 0

```python
nn.Conv1d(128, 128, 5)  # 128 → 128 filters, kernel size 5
```
- Output: `(32, 128, 12)` — 16-5+1 = 12 positions

```python
nn.ReLU()
```
- Output: `(32, 128, 12)`

### Flatten:
```python
conv_out = self.conv(x).view(x.size()[0], -1)
```
- `(32, 128, 12)` → `(32, 1536)` — flattened: 128 × 12 = 1536

### Dueling architecture — two parallel streams:

**Value stream:**
```python
nn.Linear(1536, 512) → nn.ReLU() → nn.Linear(512, 1)
```
- `(32, 1536)` → `(32, 512)` → `(32, 512)` → `(32, 1)` = **V(s)**, state value

**Advantage stream:**
```python
nn.Linear(1536, 512) → nn.ReLU() → nn.Linear(512, 3)
```
- `(32, 1536)` → `(32, 512)` → `(32, 512)` → `(32, 3)` = **A(s,a)**, per-action advantage

### Combine:
```python
return val + (adv - adv.mean(dim=1, keepdim=True))
```
- `adv.mean(dim=1, keepdim=True)` → `(32, 1)` — mean advantage across actions
- `adv - mean` → `(32, 3)` — centered advantages (sum to 0)
- `val + centered_adv` → `(32, 3)` — **final Q-values: Q(s,a) = V(s) + A(s,a) - mean(A)**

**Output:** `(32, 3)` — one Q-value per action per sample.

---

## Phase 13: Backpropagation & Weight Update

**File:** `train_model_conv.py`, Lines 81–87

```python
optimizer.zero_grad()       # clear old gradients
loss_v = common.calc_loss(...)  # compute loss (Phase 11)
loss_v.backward()           # compute gradients via chain rule
optimizer.step()            # Adam updates all net weights using lr=0.0001
eps_tracker.frame(...)      # decay epsilon: 1.0 → 0.1 over 1M steps
```

---

## Phase 14: Periodic Target Net Sync

**File:** `train_model_conv.py`, Lines 105–107

```python
@engine.on(ptan.ignite.PeriodEvents.ITERS_1000_COMPLETED)
def sync_eval(engine):
    tgt_net.sync()  # copies all weights from net → tgt_net
```
Every 1,000 iterations, the target network's weights are **replaced** with the primary network's weights.

---

## Phase 15: Validation → `validation.validation_run()`

**File:** `lib/validation.py`, Lines 15–65

```python
obs, _ = env.reset()  # get initial obs, shape (6, 20)
```

```python
obs_v = torch.tensor([obs]).to(device)  # (6,20) → (1, 6, 20) — add batch dim
out_v = net(obs_v)                       # (1, 6, 20) → (1, 3) — Q-values
```

```python
action_idx = out_v.max(dim=1)[1].item()  # (1, 3) → scalar int (0, 1, or 2)
```

```python
if np.random.random() < epsilon:          # 2% of the time:
    action_idx = env.action_space.sample()  # pick a random action instead
```

### Profit calculation (tracked separately from env rewards):
```python
profit = close_price - position - (close_price + position) * comission / 100
```
Raw profit minus commission on both sides. Example: bought at 1807, close at 1812:
- `1812 - 1807 - (1812 + 1807) * 0.1 / 100 = 5.0 - 3.619 = 1.381`

```python
profit = 100.0 * profit / position
```
Convert to percentage: `100.0 * 1.381 / 1807 = 0.0764%`

### Final output:
```python
return { key: np.mean(vals) for key, vals in stats.items() }
```
Returns averages over 100 episodes:
```python
{
    'episode_reward': 0.539,     # mean cumulative reward per episode
    'episode_steps': 487.2,      # mean steps per episode
    'order_profits': 0.023,      # mean profit per trade (%)
    'order_steps': 12.4          # mean bars held per trade
}
```

---

## Summary: Complete Data Flow

```
CSV File (raw OHLCV rows)
    │
    ▼  read_csv() — parse, filter dead bars
Prices(open, high, low, close, volume)  ← absolute values, shape (N,)
    │
    ▼  prices_to_relative() — normalize H/L/C relative to Open
Prices(open, rel_high, rel_low, rel_close, volume)
    │
    ▼  StocksEnv + State1D.encode() — slice 20-bar window + position info
Observation: np.array shape (6, 20)
    │
    ▼  PTAN Agent — epsilon-greedy action selection via net
Experience(state, action, reward, last_state) — stored in replay buffer
    │
    ▼  buffer.sample(32) → unpack_batch()
Numpy arrays: states(32,6,20), actions(32,), rewards(32,), dones(32,), next_states(32,6,20)
    │
    ▼  torch.tensor() — convert to GPU tensors
PyTorch tensors on device
    │
    ▼  DQNConv1D.forward()
    │   Conv1d(6→128, k=5): (32,6,20) → (32,128,16)
    │   ReLU + Conv1d(128→128, k=5): → (32,128,12)
    │   Flatten: → (32,1536)
    │   Value head:     → (32,1)
    │   Advantage head: → (32,3)
    │   Combine:        → (32,3) Q-values
    │
    ▼  calc_loss() — Double DQN Bellman error
MSE scalar loss
    │
    ▼  loss.backward() + optimizer.step()
Updated network weights
```
