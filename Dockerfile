# Reproducible, offline-at-runtime image for the VoiceGuard auditor.
# Base image pinned by immutable digest (tag kept for readability).
FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1

WORKDIR /app

# 1) dependencies first (cached layer); --no-deps = nothing unpinned can sneak in
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

# 2) code, policy, tests
COPY pyproject.toml README.md ./
COPY src ./src
COPY policies ./policies
COPY configs ./configs
COPY tests ./tests
COPY examples ./examples

# 3) train the classifier at BUILD time (deterministic, ~5 s) so runtime needs no network
RUN python -m voiceguard train

# Web app: `docker run -d -p 8765:8765 -v <dir>:/app/runs voiceguard:1.0.0 serve`
EXPOSE 8765
VOLUME ["/app/runs"]
ENV VOICEGUARD_RUNS=/app/runs VOICEGUARD_HOST=0.0.0.0

ENTRYPOINT ["python", "-m", "voiceguard"]
# Default = the evaluated one-command run (audit sample data + evaluate, then exit)
CMD ["demo", "--out", "/app/out"]
