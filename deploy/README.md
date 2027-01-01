# Deployment files

The live service runs on AWS ECS. It is built from the `Dockerfile` in the repo root by `.github/workflows/deploy-aws.yml`, not from the Dockerfiles in this folder.

Checked on 1 January 2027 at commit `85c6d45`.

| Path | What it is | State |
|---|---|---|
| `aws/README.md` | Document storage on the live ECS service | In use |
| `ECS_ROLLBACK.md` | What the deploy workflow does when a roll fails | In use |
| `DEPENDENCY_RISKS.md` | Notes on dependency risks | Reference |
| `PILOT.md` | Runbook for the earlier host | Out of date, kept as history |
| `onprem/` | Air-gapped install | Not runnable yet, see its README |
| `cloud/Dockerfile` | Smaller API image without the web UI or the search model | Not built by CI, not used |
| `cloud/Dockerfile.worker` | Celery worker | Does not work: this repo has no Celery and no `app.core.worker`. The worker is `python -m app.worker.run_worker` |
| `edge/Dockerfile.jetson` | NVIDIA Jetson image | Does not build: `requirements-edge.txt` is missing |

There is no Google Cloud configuration in this repo.

## Docker, locally or on any host

From the repo root. The build needs the photo model file, which is a release asset, so the GitHub CLI (`gh`) must be installed and signed in.

```bash
python scripts/fetch_model.py --image
export SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
docker compose up -d
```

`docker-compose.yml` starts Postgres with pgvector, Redis, the app on port 8000 and an ingest worker. CI runs the same stack on a fresh clone (job `compose-health` in `docker-publish.yml`).

An image (amd64 only) is published on each push to `main`:

```bash
docker pull ghcr.io/<owner>/<repo>:latest   # docker-publish.yml pushes to ghcr.io/${{ github.repository }}
```

## Settings

`SECRET_KEY` is always required. With `ENV=production` the app also refuses to start without `DATABASE_URL`, `DATA_ENCRYPTION_KEY`, `CEREBRUM_VIRGIN=false` and `CEREBRUM_DOMAIN_KITS=construction`. Model answers need `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`. `REDIS_URL` is needed when more than one web worker runs. See `.env.example` for the rest.

## Health checks

- `GET /livez`: the process is up. Touches no database. The Docker image and the deploy workflow use this one.
- `GET /ready`: 503 when the database or the model provider is not usable, an agent file is broken, or the search model does not match the index.
- `GET /health` and `GET /v1/health`: details of each part, always 200.
