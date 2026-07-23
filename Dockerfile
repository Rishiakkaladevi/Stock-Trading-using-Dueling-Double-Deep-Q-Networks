# ─────────────────────────────────────────────────────────────
# Stock Trading RL — Dockerfile
# Supports both training (train_model_conv.py) and inference.
# ─────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps needed to compile some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .

# Install ptan without its broken pytorch-ignite pin, then the rest
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir --no-deps ptan==0.8.1 \
 && pip install --no-cache-dir -r requirements-docker.txt

# Patch ptan: remove the broken stable_baselines3 import in wrappers.py
RUN python - <<'EOF'
import site, pathlib
wrappers = pathlib.Path(site.getsitepackages()[0]) / "ptan/common/wrappers.py"
if wrappers.exists():
    text = "\n".join(
        l for l in wrappers.read_text().splitlines()
        if "stable_baselines3" not in l
    )
    wrappers.write_text(text)
    print("ptan patched OK")
else:
    print("wrappers.py not found – skipping patch")
EOF

# ── Stage 2: runtime image ────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="stocktradingrl"
LABEL description="DQN Stock Trading with Reinforcement Learning"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages \
                    /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source
COPY lib/       ./lib/
COPY inference.py          .
COPY train_model_conv.py   .
COPY train_model.py        .
COPY train_model_rnn.py    .
COPY run_model.py          .
COPY check_env.py          .

# Data and saves are mounted at runtime (see docker-compose.yml)
# so we only create empty placeholder dirs here
RUN mkdir -p data saves runs

# Default command: show help (override in docker-compose or CLI)
CMD ["python", "inference.py", "--help"]
