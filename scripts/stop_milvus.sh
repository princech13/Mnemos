#!/bin/bash
# Stop Milvus. Data in ./volumes/milvus is kept.
set -e
cd "$(dirname "$0")/.."
docker compose down
