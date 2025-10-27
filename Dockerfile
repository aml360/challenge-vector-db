ARG PYTHON_VERSION=3.13

##############################
# Builder stage
##############################
FROM python:${PYTHON_VERSION}-slim AS builder

# Copy uv binaries (avoids pip install) and install build deps + Rust toolchain
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl https://sh.rustup.rs -sSf | bash -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

# Helpful uv defaults
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

WORKDIR /app

# Copy project manifests/sources needed for dependency resolution
COPY pyproject.toml uv.lock* ./
COPY packages/api ./packages/api
COPY packages/core ./packages/core
COPY packages/rindex ./packages/rindex

# Install only the API runtime dependency set (creates .venv/)
RUN --mount=type=cache,target=/root/.cache/uv \
    /bin/sh -c "set -eux; \
    uv sync --package api --frozen --no-dev"

##############################
# Runtime stage
##############################
FROM python:${PYTHON_VERSION}-slim AS runtime

# Install uv 
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Create non-root user
RUN groupadd -g 1000 appuser && \
    useradd -m -u 1000 -g appuser -s /bin/bash appuser

WORKDIR /app

# Copy pre-built virtualenv and application sources from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/packages/api /app/packages/api
COPY --from=builder /app/packages/core /app/packages/core
COPY --from=builder /app/packages/rindex /app/packages/rindex

# Ensure the app user owns the workspace
RUN chown -R appuser:appuser /app
USER appuser

ENV PATH="/app/.venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
