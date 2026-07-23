# DQN Stock Trading — Training Loop Explained
> A complete walkthrough of how `StocksEnv`, `PTAN`, and the training pipeline work together, including common misconceptions and corrections.

---

## Table of Contents
1. [Episode Management — How env resets work](#1-episode-management)
2. [What is stored in the Buffer](#2-what-is-stored-in-the-buffer)
3. [How Experiences are Generated](#3-how-experiences-are-generated)
4. [The ExperienceFirstLast Tuple](#4-the-experiencefirstlast-tuple)
5. [Why n-step skips the middle state](#5-why-n-step-skips-the-middle-state)
6. [The Second Half of the Bellman Equation](#6-the-second-half-of-the-bellman-equation)
7. [Filling the Buffer — Initial 10k](#7-filling-the-buffer--initial-10k)
8. [Training Loop — After 10k](#8-training-loop--after-10k)
9. [Where does the 1 new experience come from](#9-where-does-the-1-new-experience-come-from)
10. [How buffer.populate(1) works — Concrete Example](#10-how-bufferpopulate1-works--concrete-example)
11. [The Full Training Step on 32 Experiences](#11-the-full-training-step-on-32-experiences)
12. [MSE Loss and Backprop](#12-mse-loss-and-backprop)
13. [What Else Happens Around Training](#13-what-else-happens-around-training)
14. [Role of the Environment — Common Misconception](#14-role-of-the-environment)

---

## 1. Episode Management

### How does StocksEnv start a new episode?

`env.reset()` is called at the start of every episode. It:
- Randomly picks one stock instrument from the `_prices` dict
- Picks a **random time offset** into that stock's price history
- Resets position state (`have_position = False`, `open_price = 0.0`)

**You never call `reset()` manually.** `ExperienceSourceFirstLast` owns the episode loop and calls `reset()` automatically whenever `done=True` comes back from `env.step()`.

### When does `done=True` trigger?

Three conditions (any one ends the episode):

| Trigger | Code location | When |
|---|---|---|
| Ran out of price data | `environ.py L112` | offset reached end of CSV |
| Agent closed a position | `environ.py L103` | `reset_on_close=True` (default) |
| Hit 1000 steps | `TimeLimit` wrapper | agent never closed, kept walking |

In practice, the **most common reset** is when the agent takes the `Close` action, because `reset_on_close=True`.

---

## 2. What is Stored in the Buffer

Each entry in the buffer is a `ExperienceFirstLast` named tuple:

```python
ExperienceFirstLast = namedtuple('ExperienceFirstLast',
                       ['state', 'action', 'reward', 'last_state'])
```

| Field | Type | Meaning |
|---|---|---|
| `state` | `np.array (6, 20)` | 20-bar OHLCV price window at step **t** |
| `action` | `int` (0/1/2) | Skip / Buy / Close — action taken at step t |
| `reward` | `float` | `r_t + γ·r_{t+1}` — 2-step summed reward |
| `last_state` | `np.array (6, 20)` or `None` | Price window at step **t+2**, `None` if episode ended |

**Buffer capacity:** 100,000 entries. Oldest experiences are dropped once full (FIFO).

---

## 3. How Experiences are Generated

The flow that produces each value:

- **`state`** → from `StocksEnv.encode()` — current 20-bar OHLCV window
- **`action`** → from `agent(state)` — net outputs Q-values, ε-greedy picks action
- **`reward`** → from `env.step(action)` — real profit/loss calculated in `State.step()`
- **`last_state`** → from `env.step()` called **2 steps later** (n-step)

The env generates `state` and `reward`. The agent generates `action`. PTAN glues them together.

---

## 4. The ExperienceFirstLast Tuple

PTAN defines two namedtuples internally:

```python
# Single raw step — you never see this directly
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'done'])

# What actually goes into the buffer — n-step combined
ExperienceFirstLast = namedtuple('ExperienceFirstLast',
                       ['state', 'action', 'reward', 'last_state'])
```

"First" = `state` at step t. "Last" = `last_state` at step t+2. The middle state (t+1) is folded into the reward.

---

## 5. Why n-step Skips the Middle State

### ❓ Doubt: Why do we not consider the next step but consider the next second step as last_state?

**1-step Bellman:**
```
Q(s_t, a_t) = r_t  +  γ · max Q(s_{t+1})
                              ↑
                     bootstrap from s_{t+1}
```

**2-step Bellman (what the code uses):**
```
Q(s_t, a_t) = r_t + γ·r_{t+1}  +  γ² · max Q(s_{t+2})
              \______________/              ↑
              both rewards folded      bootstrap from s_{t+2}
              into one number
```

`s_{t+1}` is **consumed into the reward calculation**. It no longer exists as a separate state — it became part of the `reward` field. Storing it would just be regular 1-step DQN.

**Why bother with 2-step?**
In stock trading, a `Buy` at t=0 only pays off when `Close` happens many steps later. 2-step returns help the reward signal travel back to the `Buy` action **twice as fast**.

---

## 6. The Second Half of the Bellman Equation

```
Q(s_t, a_t) = [r_t + γ·r_{t+1}]  +  [γ² · max Q(s_{t+2})]
               \________________/      \__________________/
                  FIRST HALF                SECOND HALF
             rewards already collected   future estimate
```

The second half `γ² · max Q(s_{t+2})` means:

> *"What is the best possible total future reward I can get starting from `s_{t+2}`?"*

The net **estimates** this because you can't collect all future rewards — you have to stop somewhere and guess the rest.

- `max Q(s_{t+2})` = "how good is this state?"
- `γ²` = discount for being 2 steps in the future (future rewards are worth less)

In code:
```python
# common.py L54-58
next_state_actions = net(next_states_v).max(1)[1]           # best action at s_{t+2}
next_state_values  = tgt_net(next_states_v).gather(...)     # Q value of that action
target = next_state_values.detach() * gamma + rewards_v     # full Bellman target
```

`gamma` is passed as `GAMMA ** REWARD_STEPS = 0.99² = 0.9801`.

---

## 7. Filling the Buffer — Initial 10k

### ❓ Doubt: "We collect experiences by running random 20 bar sequences 100k times through a network that doesn't know what it's doing?"

**Mostly right, with corrections:**

| Your statement | Reality |
|---|---|
| "random 20 bar sequences" | 20 **consecutive** bars from a **random start point** in real price history |
| "100k times" | **10k** initial fill (`REPLAY_INITIAL`). Buffer max is 100k (`REPLAY_SIZE`) |
| "network that doesn't know what it's doing" | ✅ Net IS called but ε=1.0 so its output is **thrown away** — purely random actions |

**Corrected version:**
> We fill 10k experiences by running random actions on 20-consecutive-bar windows starting from random points in real price data, through a network that is called but completely ignored — just to warm up the buffer with diverse experiences before training starts.

---

## 8. Training Loop — After 10k

Every single iteration does all of this in order:

```
1. buffer.populate(1)     → add 1 new experience from live env
2. buffer.sample(32)      → grab 32 random past experiences
3. net(states).gather()   → net's Q prediction for action taken
4. net(last_states).max() → net picks best next action
5. tgt_net(last_states)   → frozen net scores that best action
6. target = reward + γ² × tgt_net_Q
7. loss = MSELoss(prediction, target)
8. loss.backward()        → backprop through net only
9. optimizer.step()       → update net weights
10. eps_tracker.frame()   → decay ε slightly

Every 1000 iters:
11. tgt_net.sync()        → hard copy net → tgt_net

Every 10000 iters:
12. validation_run()      → test on unseen data → save model if best
```

---

## 9. Where Does the 1 New Experience Come From

### ❓ Doubt: "Are we selecting a random position from the dataset and getting 20 consecutive bars every time we populate?"

**No.** Random position selection only happens at `env.reset()` (start of episode).

```
Episode reset → random start at bar 200
populate(1) call 1 → walk from bar 200 to 201  → store in buffer
populate(1) call 2 → walk from bar 201 to 202  → store in buffer
populate(1) call 3 → walk from bar 202 to 203  → store in buffer
...episode ends (Close action or TimeLimit)...
Episode reset → new random start at bar 450
populate(1) call N → walk from bar 450 to 451  → store in buffer
```

`exp_source` is a **live, stateful iterator**. It always remembers exactly where in the episode it left off.

---

## 10. How buffer.populate(1) Works — Concrete Example

Say we're at **bar 250**, mid-episode:

**Step 1 — t=250:**
```
state s_t: bars 231–250 → shape (6, 20)
net(s_t) → [Skip=0.3, Buy=0.7, Close=0.1]
ε=0.8 → random roll → picks Buy anyway (ε-greedy)
env.step(Buy):
  open_price set, reward_1 = -0.1 (commission), offset → 251, done=False
```

**Step 2 — t=251 (for n-step):**
```
state s_{t+1}: bars 232–251 → shape (6, 20)
net picks action: Skip
env.step(Skip):
  reward_2 = 0.0, offset → 252, done=False
```

**Stored in buffer:**
```python
ExperienceFirstLast(
    state      = bars 231-250,        # s_t
    action     = 1,                   # Buy
    reward     = -0.1 + 0.99×0.0,    # r_t + γ·r_{t+1} = -0.1
    last_state = bars 233-252         # s_{t+2}
)
```

Next `populate(1)` continues from bar 252.

---

## 11. The Full Training Step on 32 Experiences

### ❓ Doubt: "We randomly take 32 experiences and run them through the target network?"

**Both networks** see the 32 experiences, but in different roles:

| Network | Input | Does | Gets gradient? |
|---|---|---|---|
| `net` | `states` (s_t) | Predicts Q for action taken | ✅ Yes |
| `net` | `last_states` (s_{t+2}) | Picks best next action | ✅ Yes |
| `tgt_net` | `last_states` (s_{t+2}) | Scores that best action | ❌ No |

### For one experience (concrete numbers):

```
FROM BUFFER:
  state      = bars 231-250
  action     = Buy (1)
  reward     = -0.1              ← REAL profit from env, NOT from net
  last_state = bars 233-252

STEP 1 — net's prediction:
  net(state) → [Skip=0.3, Buy=0.7, Close=0.1]
  .gather(Buy) → prediction = 0.7

STEP 2 — pick best next action (net):
  net(last_state).max() → best_action = Buy (index 1)

STEP 3 — score that action (tgt_net, frozen):
  tgt_net(last_state).gather(Buy) → future_Q = 1.2

STEP 4 — Bellman target:
  target = buffer_reward + γ² × future_Q
         = -0.1 + 0.9801 × 1.2
         = 1.076

STEP 5 — Loss:
  error = 0.7 - 1.076 = -0.376
  loss  = (-0.376)² = 0.141
```

### ❓ Doubt: "We get the best action's Q value from net(state)"

**Correction:** We get the Q value of the **action actually taken** (from buffer), not the best action.

```python
# net outputs Q for ALL actions, buffer action selects which one
net(state).gather(actions)   # NOT .max()
```

### ❓ Doubt: "We add next state through net to form reward"

**Correction:** The reward is **already in the buffer** from real env interaction. The net has nothing to do with generating the reward.

---

## 12. MSE Loss and Backprop

```python
loss = MSELoss(predictions, targets)
     = mean of (prediction_i - target_i)² across all 32
```

For one experience:
```
prediction = 0.7    (net's Q guess)
target     = 1.076  (what it should have been)
error      = -0.376
squared    = 0.141
```

Squaring makes all errors positive and punishes large errors more.

**Backprop flows only through `net`:**
```
loss
  └─► state_action_values  (net's prediction)
        └─► Conv1D layers
              └─► weights nudged toward correct Q values
```

`tgt_net` values were used via `.detach()` so **no gradient flows into tgt_net**.

```python
next_state_values.detach() * gamma + rewards_v   # gradient stops at .detach()
```

---

## 13. What Else Happens Around Training

### ❓ Doubt: "So after MSE loss and backprop, are we done?"

No. Additional things happen around the loop:

**After every iteration:**
- `eps_tracker.frame()` → ε decays slightly (1.0 → 0.1 over 1M steps)

**Every 1000 iterations:**
- `tgt_net.sync()` → hard copy `net → tgt_net` (target catches up)
- Evaluate mean Q-value on 1000 saved states → save model if best

**Every 10000 iterations:**
- `validation.validation_run(env_tst, net)` — greedy run on test data
- `validation.validation_run(env_val, net)` — greedy run on unseen validation data
- Save model if best validation reward

Training **never explicitly stops** — `engine.run()` runs on an infinite `while True` generator.

---

## 14. Role of the Environment

### ❓ Doubt: "So simulation of environment is just for populating buffer, right?"

**Yes — during training.** But the env is also used for validation:

| Env | Purpose | Experiences go to buffer? |
|---|---|---|
| `env` (training) | Continuously generate experiences | ✅ Yes |
| `env_tst` (test) | Measure performance on test year | ❌ No |
| `env_val` (validation) | Measure performance + save best model | ❌ No |

Validation envs run the net **greedily** (ε=0, no random actions) on a **completely different year of data** to check if the net actually learned to trade — not just memorized the training data.

---

## Full System Diagram

```
BUFFER FILLING (continuous):
  exp_source (live env)
    │
    ├─ env.reset() → random stock, random bar offset
    ├─ walk forward step by step
    ├─ agent: net(state) → ε-greedy → action
    ├─ env.step(action) → reward, next_state
    └─ ExperienceFirstLast → buffer

TRAINING (every iteration):
  buffer.sample(32)
    │
    ├─ net(states).gather(actions)           → prediction
    ├─ net(last_states).max()               → best_action
    ├─ tgt_net(last_states).gather(best)    → future_Q
    ├─ target = buffer_reward + γ² × future_Q
    ├─ loss = MSE(prediction, target)
    ├─ loss.backward()
    └─ optimizer.step()  →  net weights updated

PERIODIC:
  every 1000 iters → tgt_net.sync()
  every 10000 iters → validation_run() → save best model
```
