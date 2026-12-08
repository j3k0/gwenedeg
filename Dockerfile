# Multi-ISA portable gwenedeg container (Linux x86-64).
#
# Targets:
#   default (runtime): minimal gwenedeg CLI + OpenAI-compatible HTTP server
#     docker build -t gwenedeg .
#     docker run --rm -p 8080:8080 -v ./models:/models:ro gwenedeg \
#       serve /models/model.gguf --host 0.0.0.0 --port 8080
#
#   meta: adds gwenedeg-meta for single-model live switching across multiple models
#     docker build --target meta -t gwenedeg-meta .
#     docker run --rm -p 8420:8420 -v ./models:/models:ro -v ./meta/local.toml:/etc/gwenedeg/meta.toml:ro \
#       gwenedeg-meta --config /etc/gwenedeg/meta.toml --host 0.0.0.0 --port 8420

FROM debian:bookworm-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev make binutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY src/ ./src/
RUN make -j"$(nproc)" portable

FROM python:3.12-slim-bookworm AS meta
COPY --from=builder /src/gwenedeg-portable /usr/local/bin/gwenedeg
COPY meta/ /opt/gwenedeg-meta/
RUN pip install --no-cache-dir /opt/gwenedeg-meta \
    && rm -rf /opt/gwenedeg-meta \
    && useradd -r -u 1000 -m gwenedeg \
    && mkdir -p /models /kv-cache /var/lib/gwenedeg-meta \
    && chown gwenedeg:gwenedeg /kv-cache /var/lib/gwenedeg-meta
USER gwenedeg
WORKDIR /
EXPOSE 8420
ENTRYPOINT ["gwenedeg-meta"]

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 1000 -m gwenedeg \
    && mkdir -p /models /kv-cache \
    && chown gwenedeg:gwenedeg /models /kv-cache
COPY --from=builder /src/gwenedeg-portable /usr/local/bin/gwenedeg
COPY --chmod=755 scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
USER gwenedeg
WORKDIR /
EXPOSE 8080
ENTRYPOINT ["docker-entrypoint.sh"]
