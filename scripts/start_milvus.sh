#!/bin/bash
# Start Milvus standalone via Docker Compose and wait until it is healthy.
set -e
cd "$(dirname "$0")/.."

if ! docker info > /dev/null 2>&1; then
    echo "Error: Docker is not running."
    exit 1
fi

docker compose up -d milvus

echo "Waiting for Milvus to become healthy..."
for _ in $(seq 1 40); do
    if curl -sf "http://localhost:${MILVUS_HEALTH_PORT:-9091}/healthz" > /dev/null; then
        echo "Milvus is healthy on localhost:${MILVUS_PORT:-19530}"
        exit 0
    fi
    sleep 3
done

echo "Milvus did not become healthy in time. Check: docker compose logs milvus"
exit 1
