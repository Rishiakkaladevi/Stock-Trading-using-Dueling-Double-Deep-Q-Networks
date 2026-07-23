# 🧠 DQNConv1D — Line-by-Line Explanation

This class implements a **Dueling Deep Q-Network (Dueling DQN)** with **1D Convolutional layers**, designed for processing sequential financial time-series data (e.g., stock price windows) to make trading decisions.

---

## Full Code

```python
class DQNConv1D(nn.Module):
    def __init__(self, shape, actions_n):
        super(DQNConv1D, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(shape[0], 128, 5),
            nn.ReLU(),
            nn.Conv1d(128, 128, 5),
            nn.ReLU(),
        )

        out_size = self._get_conv_out(shape)

        self.fc_val = nn.Sequential(
            nn.Linear(out_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.fc_adv = nn.Sequential(
            nn.Linear(out_size, 512),
            nn.ReLU(),
            nn.Linear(512, actions_n)
        )

    def _get_conv_out(self, shape):
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, x):
        conv_out = self.conv(x).view(x.size()[0], -1)
        val = self.fc_val(conv_out)
        adv = self.fc_adv(conv_out)
        return val + (adv - adv.mean(dim=1, keepdim=True))
```

---

## Line-by-Line Breakdown

### Class Declaration

```python
class DQNConv1D(nn.Module):
```
- Declares a new class called `DQNConv1D` that inherits from `nn.Module`.
- `nn.Module` is PyTorch's base class for all neural networks. Inheriting from it gives access to parameter tracking, `.to(device)`, `.parameters()`, `.state_dict()`, etc.

---

### `__init__` — Constructor

```python
def __init__(self, shape, actions_n):
```
- Defines the constructor, called once when creating an instance of the model.
- `shape`: A tuple describing the input tensor shape, typically `(channels, window_length)`.  
  e.g., `(6, 50)` means 6 features (OHLCV + position) over a 50-step time window.
- `actions_n`: The number of discrete actions the agent can take (e.g., Buy, Sell, Hold = 3).

---

```python
super(DQNConv1D, self).__init__()
```
- Calls the parent class `nn.Module`'s constructor.
- **Required** for PyTorch to properly set up internal mechanisms like parameter registration.

---

### Convolutional Feature Extractor

```python
self.conv = nn.Sequential(
    nn.Conv1d(shape[0], 128, 5),
    nn.ReLU(),
    nn.Conv1d(128, 128, 5),
    nn.ReLU(),
)
```
- `nn.Sequential(...)` chains layers into a single block — input flows through them in order.

#### Layer 1: `nn.Conv1d(shape[0], 128, 5)`
- A **1D Convolution** layer.
- `shape[0]` → number of **input channels** (e.g., 6 features per timestep).
- `128` → number of **output channels** (filters/feature maps learned).
- `5` → **kernel size**: each filter looks at 5 consecutive timesteps at a time.
- **Purpose**: Detects local temporal patterns (like candlestick formations) in the raw price data.

#### `nn.ReLU()`
- **Rectified Linear Unit** activation: `f(x) = max(0, x)`.
- Introduces non-linearity so the network can learn complex patterns.
- Sets all negative values to 0, keeping positive ones unchanged.

#### Layer 2: `nn.Conv1d(128, 128, 5)`
- Another 1D Convolution.
- Takes the 128 feature maps from the first conv, and outputs another 128.
- Kernel size 5 again — now looks at patterns across the features the first layer extracted.
- **Purpose**: Learns higher-order patterns by stacking convolutions (like a price trend derived from short-term patterns).

#### Second `nn.ReLU()`
- Same non-linearity applied after the second convolution.

---

### Dynamically Calculate Flattened Output Size

```python
out_size = self._get_conv_out(shape)
```
- Calls the helper method `_get_conv_out` to figure out how many values come out of `self.conv` after flattening.
- This is necessary because convolution output sizes depend on input size, kernel size, padding, and stride — computing it manually is error-prone.

---

### Value Stream (Dueling DQN)

```python
self.fc_val = nn.Sequential(
    nn.Linear(out_size, 512),
    nn.ReLU(),
    nn.Linear(512, 1)
)
```
- A **fully-connected (dense) network** branch that estimates the **State Value V(s)**.
- `nn.Linear(out_size, 512)`: Maps the flattened conv output to 512 hidden units.
- `nn.ReLU()`: Activation.
- `nn.Linear(512, 1)`: Outputs a **single scalar** — how good the current state is, regardless of action.

> **Intuition**: "How valuable is it to be in this market state right now?"

---

### Advantage Stream (Dueling DQN)

```python
self.fc_adv = nn.Sequential(
    nn.Linear(out_size, 512),
    nn.ReLU(),
    nn.Linear(512, actions_n)
)
```
- A parallel **fully-connected** branch that estimates the **Advantage A(s, a)** for each action.
- `nn.Linear(out_size, 512)`: Same input, same hidden size.
- `nn.ReLU()`: Activation.
- `nn.Linear(512, actions_n)`: Outputs one value **per action** — the relative advantage of taking that action in this state.

> **Intuition**: "Compared to the average action, how much better is each specific action (Buy/Sell/Hold)?"

---

### Helper: Get Convolutional Output Size

```python
def _get_conv_out(self, shape):
    o = self.conv(torch.zeros(1, *shape))
    return int(np.prod(o.size()))
```

#### `torch.zeros(1, *shape)`
- Creates a **dummy tensor** of all zeros with shape `(1, *shape)`.
- The `1` is the batch dimension (batch size = 1 for this test pass).
- `*shape` unpacks the input shape (e.g., if `shape = (6, 50)`, this creates shape `(1, 6, 50)`).

#### `self.conv(torch.zeros(1, *shape))`
- Passes the dummy tensor through `self.conv` to get the actual output tensor.
- No gradients are needed (this is just a shape calculation).

#### `int(np.prod(o.size()))`
- `o.size()` → returns the output tensor's shape as a `torch.Size` (e.g., `torch.Size([1, 128, 42])`).
- `np.prod(...)` → multiplies all dimensions together: `1 * 128 * 42 = 5376`.
- `int(...)` → converts to a Python integer.
- This is the **total number of values** after flattening the conv output (used as input size for `fc_val` and `fc_adv`).

---

### Forward Pass

```python
def forward(self, x):
```
- Defines how data flows through the network. PyTorch calls this automatically when you do `model(input)`.
- `x`: Input batch tensor of shape `(batch_size, channels, window_length)`.

---

```python
conv_out = self.conv(x).view(x.size()[0], -1)
```
- `self.conv(x)`: Passes input through the two Conv1D layers — produces shape `(batch, 128, reduced_length)`.
- `.view(x.size()[0], -1)`: **Flattens** the output.
  - `x.size()[0]` → batch size (keeps it intact).
  - `-1` → PyTorch infers this dimension automatically (flattens everything else).
  - Result shape: `(batch_size, out_size)` — a flat vector per sample.

---

```python
val = self.fc_val(conv_out)
```
- Passes the flattened features through the **Value stream**.
- Output shape: `(batch_size, 1)` — one state value per sample.

---

```python
adv = self.fc_adv(conv_out)
```
- Passes the flattened features through the **Advantage stream**.
- Output shape: `(batch_size, actions_n)` — one advantage per action per sample.

---

```python
return val + (adv - adv.mean(dim=1, keepdim=True))
```
- This is the **Dueling DQN combination formula**: `Q(s, a) = V(s) + A(s, a) - mean_a[A(s, a)]`

#### `adv.mean(dim=1, keepdim=True)`
- Computes the **mean advantage across all actions** for each sample.
- `dim=1` → average over the actions dimension.
- `keepdim=True` → keeps the shape as `(batch_size, 1)` for broadcasting.

#### `adv - adv.mean(dim=1, keepdim=True)`
- **Centers the advantages** — ensures they sum to zero across actions.
- This removes ambiguity: without this, there are infinitely many (V, A) pairs that produce the same Q. Subtracting the mean forces a unique decomposition.

#### `val + (...)`
- Adds the scalar state value to each centered advantage.
- Final output shape: `(batch_size, actions_n)` — the **Q-values** for every action.

---

## Architecture Summary

```
Input (batch, channels, window)
        │
   ┌────▼─────────────────────────┐
   │  Conv1d(channels → 128, k=5) │
   │  ReLU                        │
   │  Conv1d(128 → 128, k=5)      │
   │  ReLU                        │
   └────────────┬─────────────────┘
                │ Flatten
        ┌───────┴───────┐
        │               │
   ┌────▼────┐     ┌────▼─────┐
   │ fc_val  │     │ fc_adv   │
   │ 512→1   │     │ 512→N    │
   └────┬────┘     └────┬─────┘
        │               │
        └──── Q = V + (A - mean(A)) ────▶ Q-values per action
```

---

## Key Concepts

| Concept | Description |
|---|---|
| **Dueling DQN** | Splits Q into Value + Advantage for more stable learning |
| **Conv1D** | Extracts temporal patterns from sequential price data |
| **Flattening** | Converts 2D conv output to 1D for fully-connected layers |
| **Advantage centering** | `A - mean(A)` ensures identifiability of V and A |
| **`_get_conv_out`** | Avoids manual size calculation by doing a dummy forward pass |
