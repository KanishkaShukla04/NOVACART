# =============================================================================
# NovaCart Intelligence — production container image
#
# Multi-stage build:
#   builder  — compiles wheels for every dependency against the build toolchain
#   models   — pre-downloads the Sentence Transformer so runtime never egresses
#   runtime  — slim, non-root, no compilers, no build caches
#
# Build:  docker build -t novacart-intelligence:1.0.0 .
# Run:    docker run --env-file .env -p 8000:8000 novacart-intelligence:1.0.0
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1 — build wheels
# -----------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

# Build toolchain is needed for packages without manylinux wheels; it never
# reaches the runtime image.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        build-essential \
        gcc \
        g++ \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt ./

# Install the CPU-only torch build first so the CUDA wheels (~2.5 GB) are never
# pulled in as a transitive dependency of sentence-transformers.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.5.1" \
    && /opt/venv/bin/pip install -r requirements.txt


# -----------------------------------------------------------------------------
# Stage 2 — bake the embedding model into the image
# -----------------------------------------------------------------------------
FROM builder AS models

ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TRANSFORMERS_OFFLINE=0

ARG EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# Downloading at build time keeps container start-up fast and lets the runtime
# container run with no outbound access to huggingface.co.
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('${EMBEDDING_MODEL_NAME}', device='cpu')" \
    && find /opt/models -name '*.h5' -delete \
    && find /opt/models -name '*.ot' -delete \
    && find /opt/models -name '*.msgpack' -delete


# -----------------------------------------------------------------------------
# Stage 3 — runtime
# -----------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="NovaCart Intelligence" \
      org.opencontainers.image.description="Enterprise RAG API over the NovaCart knowledge base" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.licenses="Proprietary"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    ANONYMIZED_TELEMETRY=False \
    OMP_NUM_THREADS=1 \
    APP_HOME=/app

# curl is required by the container healthcheck; libgomp1 by torch/onnxruntime.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        curl \
        libgomp1 \
        tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 novacart \
    && useradd --uid 10001 --gid novacart --create-home --shell /usr/sbin/nologin novacart

COPY --from=builder --chown=root:root /opt/venv /opt/venv
COPY --from=models  --chown=root:root /opt/models /opt/models

WORKDIR ${APP_HOME}

COPY --chown=novacart:novacart app ./app
COPY --chown=novacart:novacart tests ./tests
COPY --chown=novacart:novacart pytest.ini ./

# Persisted state lives here and is expected to be a mounted volume.
RUN mkdir -p ${APP_HOME}/data/chroma ${APP_HOME}/data/uploads ${APP_HOME}/logs \
    && chown -R novacart:novacart ${APP_HOME}/data ${APP_HOME}/logs

USER novacart

VOLUME ["/app/data", "/app/logs"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl --fail --silent --show-error http://127.0.0.1:8000/health || exit 1

# tini reaps zombies and forwards SIGTERM so uvicorn shuts down gracefully.
ENTRYPOINT ["/usr/bin/tini", "--"]

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*", \
     "--timeout-keep-alive", "30", \
     "--timeout-graceful-shutdown", "30", \
     "--log-config", "/dev/null", \
     "--no-access-log"]