# MyPGx Risk Predictor — multi-stage build.
#
# Stage 1 installs the pinned dependency set into a virtualenv; stage 2 copies
# only that venv and the source, so no compiler toolchain, no pip cache and no
# build headers reach the runtime image.
#
# Base image: python:3.13-slim, NOT 3.11.
#   requirements.lock.txt is frozen from a Python 3.13 environment, and several
#   pins in it (pandas 3.x, numpy 2.5.x) publish no wheels for 3.11, so a 3.11
#   image would either fail to build or silently resolve to different versions —
#   which would defeat the point of having a lock file at all. The project's
#   declared floor stays `requires-python = ">=3.10"`; the *image* is pinned to
#   the interpreter the lock file was produced under. See docs/assumptions.md
#   A10.1.

# ---------------------------------------------------------------------------
# Stage 1 — builder
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# libgomp1 is LightGBM's and XGBoost's OpenMP runtime. It is needed at run time
# too, so it is installed in both stages rather than copied.
RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependencies first, so a source-only change does not reinstall them.
COPY requirements.lock.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.lock.txt

# Then the package itself, installed without its dependencies: the lock file is
# authoritative, and letting pip resolve again here could lift a pin.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-deps .

# ---------------------------------------------------------------------------
# Stage 2 — runtime
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

LABEL org.opencontainers.image.title="MyPGx Risk Predictor" \
      org.opencontainers.image.description="Population pharmacogenomic drug-incompatibility risk analytics for Malaysia's multi-ethnic population. Research prototype; not a medical device." \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/your-org/mypgx-risk-predictor"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MYPGX_CONFIG=/app/config.yaml

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root. The image serves a web API; running it as root would mean a
# container escape starts with the host's root, and nothing here needs it.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin mypgx

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# The committed inputs travel with the image, so a container runs end to end
# with zero downloads — the same guarantee a fresh clone has.
COPY --chown=mypgx:mypgx config.yaml pyproject.toml README.md ./
COPY --chown=mypgx:mypgx src/ ./src/
COPY --chown=mypgx:mypgx app/ ./app/
COPY --chown=mypgx:mypgx docs/ ./docs/
COPY --chown=mypgx:mypgx data/seed/ ./data/seed/
COPY --chown=mypgx:mypgx data/sample/ ./data/sample/
# The manual-download instructions, so an in-container error that points at
# data/raw/README.md points at a file that is actually there.
COPY --chown=mypgx:mypgx data/raw/README.md ./data/raw/README.md

# Written at run time by the pipeline; created here so the non-root user owns
# them even when no volume is mounted over them.
RUN mkdir -p /app/data/processed /app/data/raw /app/outputs/figures \
    /app/outputs/tables /app/outputs/models /app/outputs/reports \
    && chown -R mypgx:mypgx /app/data /app/outputs

USER mypgx

EXPOSE 8000 8501

# Hits the API's own liveness endpoint, which reports the data mode and what is
# actually loaded rather than merely that a socket is open. Start period allows
# for the lifespan: it simulates 400,000 synthetic patients before serving.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "mypgx.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
