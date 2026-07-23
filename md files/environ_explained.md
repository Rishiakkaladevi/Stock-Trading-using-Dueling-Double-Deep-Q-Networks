# `environ.py` — Deep Explanation with Training Examples

---

## Big-Picture Role

`environ.py` is the **world** that the trading agent lives in. It does three things:

1. Tells the agent **what the world looks like right now** (observation).
2. Accepts the agent's **action** and moves time forward one bar.
3. Returns a **reward** and a **done flag** so the agent knows whether to keep going.

Everything in `train_model_conv.py` feeds through `StocksEnv`, which internally delegates all real work to `State` (or `State1D`).

---

## The `Actions` Enum  *(lines 15-18)*

```python
class Actions(enum.Enum):
    Skip  = 0   # Do nothing this bar
    Buy   = 1   # Open a long position at the current close price
    Close = 2   # Sell the open position at the current close price
```

The neural network outputs **one integer (0, 1, or 2)**. `StocksEnv.step()` wraps that integer with `Actions(action_idx)` to turn it into a named constant, which then flows into `State.step()`.

> **Why an Enum?** It prevents invalid actions. If the network somehow outputs `5`, the `Actions(5)` call raises a `ValueError` immediately.

---

## The `State` Class  *(lines 21-117)*

`State` manages everything that changes **bar by bar**:

- Which price array we're looking at (`_prices`)
- Where we currently are in that array (`_offset`)
- Whether we're currently holding a stock (`have_position`)
- The price at which we opened that position (`open_price`)

### `__init__` — Configuration Parameters

```python
def __init__(self, bars_count, commission_perc,
             reset_on_close, reward_on_close=True,
             volumes=True):
```

| Parameter | What it controls |
|---|---|
| `bars_count` | How many historical bars to include in one observation (e.g., 20). |
| `commission_perc` | Trading fee deducted on every buy/sell (e.g., 0.1 = 0.1%). |
| `reset_on_close` | If `True`, closing a position ends the episode immediately. |
| `reward_on_close` | If `True`, profit is only rewarded when you *close* the position. If `False`, reward is given *each bar* the position is open (step-by-step PnL). |
| `volumes` | Whether to include trading volume as a 4th price feature. |

In `train_model_conv.py`:
```python
env = environ.StocksEnv(stock_data, bars_count=20, state_1d=True, volumes=True)
```
So `bars_count=20`, `volumes=True`, `reward_on_close=False` (the default), `reset_on_close=True` (the default).

---

### `reset(prices, offset)` — Start of an Episode

```python
def reset(self, prices, offset):
    self.have_position = False   # no stock held at episode start
    self.open_price = 0.0
    self._prices = prices        # the Prices namedtuple for the chosen stock
    self._offset = offset        # the bar index we start on
```

**Example:**  
Imagine the YNDX dataset has 250 bars (trading days). `StocksEnv.reset()` picks a random `offset`, say `45`. After `State.reset(yndx_prices, 45)`:

- `_offset = 45` → we're currently "sitting" at bar 45 in the dataset.
- The next `encode()` call will look back at bars 26–45 (the last 20 bars including the current one).

---

### `shape` Property — Observation Size

```python
@property
def shape(self):
    if self.volumes:
        return 4 * self.bars_count + 1 + 1,   # e.g. 4*20 + 2 = 82
    else:
        return 3 * self.bars_count + 1 + 1,   # e.g. 3*20 + 2 = 62
```

With `bars_count=20` and `volumes=True`, each observation is a **flat vector of 82 numbers**.

Breakdown: `[H, L, C, V] × 20 bars = 80 features`, plus `1 position flag` + `1 profit float` = **82 total**.

---

### `encode()` — Building the Observation Vector  *(lines 53-76)*

This is called **every single step** to produce what the neural network sees.

```python
def encode(self):
    res = np.ndarray(shape=self.shape, dtype=np.float32)  # empty array, shape (82,)
    shift = 0
    for bar_idx in range(-self.bars_count+1, 1):   # -19, -18, ..., -1, 0
        ofs = self._offset + bar_idx               # actual index in price array
        res[shift] = self._prices.high[ofs]        # normalized high
        shift += 1
        res[shift] = self._prices.low[ofs]         # normalized low
        shift += 1
        res[shift] = self._prices.close[ofs]       # normalized close
        shift += 1
        if self.volumes:
            res[shift] = self._prices.volume[ofs]  # normalized volume
            shift += 1
    res[shift] = float(self.have_position)         # 0.0 or 1.0
    shift += 1
    if not self.have_position:
        res[shift] = 0.0                           # no position → profit = 0
    else:
        res[shift] = self._cur_close() / self.open_price - 1.0  # relative profit
    return res
```

**Concrete Example:**  

Suppose `_offset = 45`, `bars_count = 20`, `have_position = True`, `open_price = 100.0`, current close = 102.0.

The loop iterates `bar_idx = -19, -18, ..., 0` → reads bars 26, 27, ..., 45.

Result array positions:
```
res[0]  = high[26]
res[1]  = low[26]
res[2]  = close[26]
res[3]  = volume[26]
res[4]  = high[27]
...
res[78] = high[45]
res[79] = low[45]
res[80] = close[45]
res[81] = volume[45]       ← that's shift=79 after the loop, then:
res[80] = 1.0              ← have_position = True
res[81] = 102.0/100.0 - 1.0 = 0.02   ← 2% unrealized profit
```

> **Key insight:** All price values are *relative* (normalized by the `data.py` loader), so the network sees price *changes*, not absolute prices. This makes the model generalize across different stocks and time periods.

---

### `_cur_close()` — Real Price at Current Bar  *(lines 78-84)*

```python
def _cur_close(self):
    open  = self._prices.open[self._offset]
    rel_close = self._prices.close[self._offset]
    return open * (1.0 + rel_close)
```

`data.py` stores `close` as a **relative value** (e.g., `close = 0.005` means "closed 0.5% above its own open"). To recover the real close price:

```
real_close = open_price_of_that_bar * (1 + relative_close)
```

**Example:**  
- `open[45] = 200.5` (absolute open price of bar 45)
- `close[45] = 0.003` (bar 45 closed 0.3% above its open)
- `_cur_close() = 200.5 * (1 + 0.003) = 201.1015`

This is used to compute the profit when a position is being held.

---

### `step(action)` — The Core Simulation Loop  *(lines 86-117)*

This is the engine. Called once per bar. It processes the action, updates profit, advances time, and returns `(reward, done)`.

```python
def step(self, action):
    reward = 0.0
    done = False
    close = self._cur_close()   # real close price at CURRENT bar (before advance)
```

#### Branch 1: BUY (and not already holding)
```python
if action == Actions.Buy and not self.have_position:
    self.have_position = True
    self.open_price = close        # record entry price
    reward -= self.commission_perc # e.g. -0.1
```

**Example:** At bar 45, close = 201.10, commission = 0.1%  
→ `reward = -0.1`, `open_price = 201.10`, `have_position = True`

#### Branch 2: CLOSE (and currently holding)
```python
elif action == Actions.Close and self.have_position:
    reward -= self.commission_perc   # sell commission
    done |= self.reset_on_close      # episode might end here
    if self.reward_on_close:
        reward += 100.0 * (close / self.open_price - 1.0)  # profit in %
    self.have_position = False
    self.open_price = 0.0
```

**Example:** Opened at 201.10, close is now 204.50, commission = 0.1%  
→ `profit = 100 * (204.50/201.10 - 1) = 1.69%`  
→ `reward = -0.1 + 1.69 = 1.59`

#### Skip (or invalid action):
No action is taken on the position. `reward` stays 0.

#### Time Advances:
```python
self._offset += 1           # move to the next bar
prev_close = close
close = self._cur_close()   # close price of the NEW current bar
done |= self._offset >= self._prices.close.shape[0] - 1   # end of data?
```

#### Step-by-step Reward (when `reward_on_close=False`):
```python
if self.have_position and not self.reward_on_close:
    reward += 100.0 * (close / prev_close - 1.0)
```

**Example:** Bar 45 close = 201.10, bar 46 close = 202.00, holding position:  
→ `reward += 100 * (202.00/201.10 - 1) = 0.448`

> **Design choice explained:** With `reward_on_close=True`, the agent gets one big reward when it closes. With `reward_on_close=False` (default in training), it gets a small reward every step, which gives much more frequent training signal and speeds up learning.

---

## `State1D` Class  *(lines 120-146)*

`State1D` is a **subclass of `State`** that overrides only `shape` and `encode()`. Everything else (`step`, `reset`, `_cur_close`) is inherited unchanged.

### Why Does It Exist?
`DQNConv1D` (the neural net) expects input shaped as `(channels, length)` — like an image with channels. `State1D` restructures the same data into this 2D format.

### `shape` Property:
```python
@property
def shape(self):
    if self.volumes:
        return (6, self.bars_count)   # e.g. (6, 20)
    else:
        return (5, self.bars_count)   # e.g. (5, 20)
```

With `volumes=True` and `bars_count=20`: shape is **(6, 20)** — think of it as 6 channels, each 20 time steps long.

| Row (channel) | Content |
|---|---|
| `res[0]` | High prices for bars 26–45 |
| `res[1]` | Low prices for bars 26–45 |
| `res[2]` | Close prices for bars 26–45 |
| `res[3]` | Volume for bars 26–45 |
| `res[4]` | Position flag (entire row = `1.0` or `0.0`) |
| `res[5]` | Relative profit (entire row = same value across all 20 cols) |

### `encode()`:
```python
def encode(self):
    res = np.zeros(shape=self.shape, dtype=np.float32)  # (6, 20), all zeros
    start = self._offset - (self.bars_count - 1)        # e.g. 45 - 19 = 26
    stop  = self._offset + 1                            # e.g. 46

    res[0] = self._prices.high[start:stop]    # shape: (20,)
    res[1] = self._prices.low[start:stop]
    res[2] = self._prices.close[start:stop]
    if self.volumes:
        res[3] = self._prices.volume[start:stop]
        dst = 4
    else:
        dst = 3
    if self.have_position:
        res[dst]   = 1.0                                      # entire row = 1.0
        res[dst+1] = self._cur_close() / self.open_price - 1.0  # entire row = profit
    return res
```

**Example output (6×20 matrix):**
```
res[0] = [0.0031, 0.0028, ..., 0.0015]   ← high values for 20 bars
res[1] = [0.0019, 0.0017, ..., 0.0008]   ← low values
res[2] = [0.0025, 0.0023, ..., 0.0011]   ← close values
res[3] = [0.4213, 0.3981, ..., 0.5102]   ← volume values
res[4] = [1.0, 1.0, 1.0, ..., 1.0]       ← have_position = True
res[5] = [0.02, 0.02, ..., 0.02]         ← 2% profit, broadcast across all 20 cols
```

> **Note:** Position flag and profit are broadcast as **constant rows** across the time dimension. This is intentional — the Conv1D filters slide across the time axis and will see this constant signal combined with price patterns, which teaches the network to incorporate position context when evaluating price movements.

---

## `StocksEnv` Class  *(lines 149-217)*

This is the **Gymnasium-compliant wrapper**. It's what `ptan` and `ignite` interact with directly.

### `__init__` — Initialization
```python
def __init__(self, prices, bars_count=DEFAULT_BARS_COUNT,
             commission=DEFAULT_COMMISSION_PERC,
             reset_on_close=True, state_1d=False,
             random_ofs_on_reset=True, reward_on_close=False,
             volumes=False):
```

Key setup steps:
1. **Chooses State type:** `State1D` if `state_1d=True`, else `State`.
2. **Defines `action_space`:** `Discrete(3)` — the agent can output 0, 1, or 2.
3. **Defines `observation_space`:** `Box` with shape from `_state.shape` — tells the neural network the input size.

```python
self.action_space = gym.spaces.Discrete(n=3)
self.observation_space = gym.spaces.Box(
    low=-np.inf, high=np.inf, shape=(6, 20), dtype=np.float32)
```

---

### `reset(seed, options)` — Starting a New Episode  *(lines 175-189)*

Called by `ptan` after every episode ends.

```python
def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    instruments = list(self._prices.keys())                         # e.g. ["YNDX"]
    self._instrument = instruments[self.np_random.integers(...)]    # pick random stock
    prices = self._prices[self._instrument]                         # get its data
    bars = self._state.bars_count                                   # 20
    if self.random_ofs_on_reset:
        offset = int(self.np_random.integers(
            bars, prices.high.shape[0] - bars * 10 + bars))        # random start
    else:
        offset = bars                                               # fixed start
    self._state.reset(prices, offset)                              # reset State object
    obs = self._state.encode()                                     # first observation
    return obs, {}
```

**Example:**  
- Dataset has 250 bars. `bars_count=20`.
- Valid range for `offset`: `integers(20, 250 - 200 + 20)` = `integers(20, 70)`.
- Picks `offset = 47`.
- Returns a `(6, 20)` numpy array as the first observation.

> **Why limit the upper bound?** `prices.high.shape[0] - bars * 10 + bars` ensures there's at least `bars * 10 = 200` bars remaining after the chosen start, giving the episode enough runway to be meaningful.

---

### `step(action_idx)` — One Timestep  *(lines 191-199)*

```python
def step(self, action_idx):
    action = Actions(action_idx)           # e.g. 1 → Actions.Buy
    reward, done = self._state.step(action)
    obs = self._state.encode()
    info = {
        "instrument": self._instrument,
        "offset": self._state._offset
    }
    return obs, reward, done, False, info
```

This is the standard Gymnasium `step()` signature. It returns:
- `obs` — the new state observation after the action
- `reward` — what the agent earned
- `done` — whether the episode is over (terminated)
- `False` — `truncated` flag (always False here; TimeLimit wrapper handles this)
- `info` — diagnostic data (which stock, which bar)

---

### `from_dir(data_dir, **kwargs)` — Convenience Constructor  *(lines 211-217)*

```python
@classmethod
def from_dir(cls, data_dir, **kwargs):
    prices = {
        file: data.load_relative(file)
        for file in data.price_files(data_dir)
    }
    return StocksEnv(prices, **kwargs)
```

Scans a directory for all CSV price files, loads them all, and creates one environment that randomly picks between them at each episode reset. This allows training on **multiple stocks simultaneously**.

---

## Full Training Loop: How It All Connects

Here is the **sequence of calls** for a single training step, traced end-to-end:

```
engine.run(batch_generator(buffer, 10000, 32))
    │
    ├── buffer.populate(1)                          ← request 1 new experience
    │       │
    │       └── exp_source.step()                  ← ptan asks the agent for an action
    │               │
    │               ├── env.step(last_obs)          ← network forward pass → action
    │               │       │
    │               │       ├── Actions(action_idx) ← e.g. Actions.Buy
    │               │       ├── state.step(action)  ← compute reward, advance _offset
    │               │       └── state.encode()      ← build new (6,20) observation
    │               │
    │               └── stores (state, action, reward, next_state) in buffer
    │
    ├── buffer.sample(32)                           ← grab 32 random experiences
    │
    └── process_batch(engine, batch)
            │
            ├── common.calc_loss(batch, net, tgt_net, ...)
            ├── loss.backward()
            └── optimizer.step()                   ← update network weights
```

---

## Episode Lifecycle: Step-by-Step Example

Let's walk through a short episode with `bars_count=20`, `volumes=True`, `reward_on_close=False`:

| Step | `_offset` | Action | `have_position` | `open_price` | reward |
|---|---|---|---|---|---|
| **reset** | 45 | — | False | 0.0 | — |
| 1 | 45→46 | Skip (0) | False | 0.0 | 0.0 |
| 2 | 46→47 | Buy (1) | True | 201.10 | -0.1 (commission) |
| 3 | 47→48 | Skip (0) | True | 201.10 | +0.45 (bar PnL) |
| 4 | 48→49 | Skip (0) | True | 201.10 | -0.20 (bar PnL, price fell) |
| 5 | 49→50 | Close (2) | False | 0.0 | -0.1 (commission) |
| — | episode ends (`reset_on_close=True`) | — | — | — | — |

**Total episode reward = -0.1 + 0.0 + 0.45 - 0.20 - 0.1 = +0.05**

The agent made a tiny profit after commissions. Over millions of steps, the network learns which bar patterns (in that 6×20 observation matrix) tend to lead to profitable outcomes.

---

## Summary: Key Design Decisions

| Decision | Why |
|---|---|
| Relative prices (not absolute) | Model generalizes across different stocks and price levels |
| Commission penalty | Discourages over-trading; forces the agent to only trade when confident |
| `reward_on_close=False` during training | Denser reward signal → faster learning |
| `reset_on_close=True` | Creates many short episodes → more diverse training experiences |
| Random offset on reset | Prevents the agent memorizing a fixed path through the data |
| `State1D` 2D layout `(6, 20)` | Enables 1D convolution to slide across the time axis and detect temporal price patterns |
| Position flag + profit as constant rows | Conv1D can correlate "am I holding? / am I profitable?" with price structure in one pass |
