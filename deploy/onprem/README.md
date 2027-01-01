# On-premise, air-gapped deployment

A plan and first files for running The Shovel on the customer's own hardware with no outside calls: the app, Postgres with pgvector and a local Ollama model server in Docker Compose.

> **Status: not runnable yet.** Checked by reading on 1 January 2027 at commit `85c6d45`. The stack has not been built on a Docker host.

## What exists

- The `DEPLOYMENT_PROFILE=onprem` switch and the boot check in `app/core/deployment_profile.py`, tested by `tests/test_deployment_profile_onprem.py`. The app refuses to start when a setting would call outside the box: a cloud model provider, a missing offline flag, a remote credential, or an address outside the box. It names every offending setting. The check covers configuration only; network isolation is the job of the host.
- The embedding identity check in `app/core/rag/vector_store.py`: the app refuses to serve when the stored documents were indexed with a different search model.
- The compose file, image file, install and backup scripts listed below.

## What is missing or known to be wrong

1. **No local model provider.** The app supports only DeepSeek and OpenRouter. `LLM_PROVIDER` must stay unset on the box, and the boot check refuses `ollama`. The app would run without a model, where only the registered calculators answer. The `ollama` service in the compose file is not used by the app.
2. **The base image needs a file `install.sh` does not fetch.** Run `python scripts/fetch_model.py --image` in the repo root first (needs the GitHub CLI and network).
3. **The on-premise image build is expected to fail.** The base image already sets the offline flags, and `Dockerfile.onprem` then tries to download the search model into a new folder, `/opt/models/hf`.
4. **`install.sh` writes an invalid `DATA_ENCRYPTION_KEY`.** The app needs a Fernet key. Make one with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"` and put it in `onprem.env`.
5. **The construction kit is not switched on.** `onprem.env.example` does not set `CEREBRUM_VIRGIN=false` and `CEREBRUM_DOMAIN_KITS=construction`, so the app would load only the generic blocks.
6. A boot manifest and a disk test at start, which an earlier version of this page described, are not in the code.

## Files

| File | Purpose |
|------|---------|
| `docker-compose.yml` | App, Postgres and Ollama. Only port 8000 is published |
| `Dockerfile.onprem` | Extends the base image with the search model and the offline flags, and tests an offline load during the build |
| `onprem.env.example` | Settings template |
| `install.sh` | Writes `onprem.env` with local secrets, builds, pulls the Ollama model, starts, waits for `/health` |
| `backup.sh`, `restore.sh` | Dump and restore Postgres and the app data volume. Not tested |

## Intended steps, once the points above are fixed

```bash
cd deploy/onprem
./install.sh
curl http://localhost:8000/health
```

`install.sh` needs network for the image build and the model download. For a box with no network, run it on a staging machine and carry the results over:

```bash
# On the staging machine:
docker save the-fork:onprem pgvector/pgvector:pg16 ollama/ollama:latest \
  | gzip > fork-images.tar.gz
docker run --rm -v onprem_ollama_models:/m -v "$PWD":/out alpine \
  tar czf /out/ollama-models.tar.gz -C /m .

# On the target box, with both archives and this folder:
gunzip -c fork-images.tar.gz | docker load
docker volume create onprem_ollama_models
docker run --rm -v onprem_ollama_models:/m -v "$PWD":/in alpine \
  tar xzf /in/ollama-models.tar.gz -C /m
docker compose --env-file onprem.env up -d
```

The first admin account comes from `BOOTSTRAP_USER_EMAIL` and `BOOTSTRAP_USER_PASSWORD` in `onprem.env`.

## Hardware

Candidate models and memory estimates for a 24 GB graphics card are in `docs/LOCAL_MODEL_DECISION.md`. The 14B and 32B models there were never run on the target hardware.

ARM64 (Jetson) is not supported: `deploy/edge/Dockerfile.jetson` needs `requirements-edge.txt`, which does not exist.
