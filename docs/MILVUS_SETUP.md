# Milvus Setup

This project uses Milvus standalone in a single container (embedded etcd, local
storage), defined in [`docker-compose.yml`](../docker-compose.yml). It pins
`milvusdb/milvus:v2.4.17`. `milvusdb/milvus:latest` (v3) was not compatible with
this setup, and the multi-service etcd + MinIO compose it replaces could not pull
its MinIO image.

## Start

```bash
docker compose up -d milvus      # or ./scripts/start_milvus.sh (waits for health)
curl http://localhost:9091/healthz   # prints OK
```

The first start takes up to a minute. Data is stored in `./volumes/milvus`
(gitignored).

## Stop

```bash
docker compose down              # keeps data
# or ./scripts/stop_milvus.sh
```

To wipe all vectors: stop Milvus, then delete `./volumes/milvus`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MILVUS_PORT` | `19530` | Host port for the gRPC endpoint |
| `MILVUS_HEALTH_PORT` | `9091` | Host port for `/healthz` |
| `MILVUS_DATA_DIR` | `./volumes/milvus` | Where data is stored |

The app reads host and port from the `[milvus]` section of
[`config.toml`](../config.toml). If you change `MILVUS_PORT`, change it there too.

## Troubleshooting

- **Port already in use**: another Milvus container is running. Check
  `docker ps`, remove it (`docker rm -f <name>`), or set `MILVUS_PORT` and
  `MILVUS_HEALTH_PORT` to free ports.
- **Container restarts or exits**: `docker compose logs milvus`. Make sure the
  image tag is still `v2.4.17`.
- **App cannot connect**: confirm `curl localhost:9091/healthz` returns `OK`,
  then `python main.py cli status`.
- **Apple Silicon**: the image runs natively on arm64; no emulation flag needed.
