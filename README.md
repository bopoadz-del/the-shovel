# The Shovel (the-shovel)

A construction project assistant: upload project documents (contracts, specs, drawings, bills of quantities, programmes) and ask questions, or ask for a bill, a schedule or a take-off.
FastAPI backend, React frontend, Postgres with pgvector, and an agent runtime that calls DeepSeek or OpenRouter. Many files in this repo still use the older names "The Fork" and "Cerebrum Blocks" for the same product.

Live address: [theshovel.ai](https://theshovel.ai). Support: [support@theshovel.ai](mailto:support@theshovel.ai).

---

## Status

Checked on 1 January 2027 at commit `85c6d45`.

| | |
|---|---|
| State | Live, and changed often |
| Deployment | AWS ECS. A push to `main` deploys once the `tests` workflow has passed on it, also when only documents changed. When several pushes wait, only the newest is tested and deployed ([deploy-aws.yml](.github/workflows/deploy-aws.yml)) |
| Live service | On 1 January 2027 the `health-watch` workflow got HTTP 200 from `/livez` and `/ready`, and the live build was this commit |
| CI on this commit | `tests`, `lint`, `dependency-audit` and `Docker Build and Publish` passed, and `deploy-aws` confirmed the new build live |
| Nightly browser tests | `browser-nightly` has failed every night since 9 December 2026. On 1 January 2027 5 tests failed and 19 passed |
| Nightly live smoke test | `smoke-live` asks the live service for the same long answer three times. It passed on 1 January 2027. On 31 December one of the three tries got no answer |
| Last activity | 31 December 2026: "A link to one chat opens that chat, also when it passes the sign-in page (#1137)" |

For the state today, see the Actions tab, and `build_sha` in `https://theshovel.ai/livez`.

---

## What works

"Works" here means the code is there and tests in `tests/` cover it. It does not mean that every answer is right: see the next section.

- **Questions about project documents.** Hybrid search (vectors plus full text) over the project's own documents, with sources shown beside the answer. A search can be kept to one document type. The end-to-end tests cover a citation that resolves to a real document, one project never seeing another's content, and refusing a figure that is not in the documents (`tests/e2e/test_f3` to `test_f5`).
- **Bills of quantities** read from PDF, Excel and CSV, and priced (`app/blocks/boq_processor.py`, `app/lib/boq_pricing.py`).
- **Drawing take-off** from DXF and PDF, including schedules and title blocks (`app/blocks/drawing_qto.py`, `tests/e2e/test_f6`, `test_f7`). DWG is refused with a message to export DXF or PDF.
- **Schedules**: work breakdown, critical path (early and late dates, float) and Excel, Word and PDF export (`app/lib/pm_computations.py`, `app/routers/exports.py`). Primavera `.xer` files are read by `app/blocks/primavera_parser.py`.
- **Calculators**: registered engineering, quantity and commercial formulas (`app/lib/construction_formulas*.py`). A formula is called certified only when it names its standard and reproduces the cases worked by hand in [tests/hand_values](tests/hand_values/README.md).
- **Model-written code** for sums and tables, run in a restricted child process with no files and no network (`app/core/sandbox.py`, `app/core/sandbox_process.py`). The model reaches it through `app/blocks/formula_executor_v2.py`, or in driver mode through `app/agents/base/code_runner.py`. This is the only place where code from the model runs (`tests/test_code_runs_in_one_place.py`).
- **Steps and Stop.** The chat shows each step while an answer is worked out, and the user can stop it (`tests/test_steps_from_server_to_page.py`, `tests/test_chat_stop_http.py`).
- **Construction knowledge base** of general rules (see below).
- **Accounts and isolation**: sign-in, project ownership checks, admin-only routes under `/v1/admin/*`, optional encryption of stored files. An admin can add users and change their role. A password change or a sign-out ends every earlier session.
- **Deleting**: deleting a project archives it. An admin can restore it, or remove it for good with its files (`tests/test_project_purge.py`, [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md)).

Only in driver mode, which is off by default (see the next section):

- **Looking at a page.** The model can open one page of a project document, such as a drawing or a scan, as an image (`app/agents/base/page_view.py`, `tests/test_the_model_sees_the_page.py`).
- **Working notes.** The model keeps notes for a project or for one user. An admin can keep or discard them on the Admin page (`app/core/llm_memory.py`, `tests/test_llm_memory_scope.py`).

## What does not work, is off, or is not proven

- **Not every answer carries a citation.** When the search finds nothing good enough, the answer has no source list.
- **Quality gate not met.** The `eval-battery` workflow asks the live service a fixed question set. Its last run, on 8 November 2026, passed 23 of 29 against a bar of 27. It had not run again by 1 January 2027.
- **Retrieval quality.** The last recall measurement in the repo is from August 2026 and was below the target. See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md). Parts of that page are older than the code.
- **Functions that still return nothing** are listed in [docs/KNOWN_INCOMPLETE.md](docs/KNOWN_INCOMPLETE.md): parts of the O&M manual, material deliveries from voice reports, bid comparison gaps, and three procurement analyses. `scripts/audit_stubs.py` fails CI if an empty function is not on that page.
- **Site photo observations** are a prompt for a person to look, not a quality record. The measured recall is in [docs/PHOTO_INTELLIGENCE_EVAL.md](docs/PHOTO_INTELLIGENCE_EVAL.md).
- **Off by default in the code:** Oracle Aconex connector (`ACONEX_ENABLED`), reranker (`RERANK_ENABLED`), layered authority ranking (`RAG_LAYERED`), background ingest worker (`INGEST_WORKER_ENABLED`), and learning engine (`LEARNING_ENGINE_ENABLED`). The settings on the live service were not checked for this page.
- **Driver mode** (`DRIVER_MODE`), where the model picks its own tools, is off by default in the code. `DRIVER_MODE=on` turns it on for every chat turn, and `DRIVER_MODE=request` for every turn except a request that says `X-Fork-Driver: off`. A project whose profile sets `answer_path` to `catalogue` uses it whatever the setting. The live setting was not checked.
- **Built, with a switch that is off by default** (`app/core/features.py`; an admin sees them all at `/v1/admin/features`):
  - Scheduler, which asks a user's question again at set times (`SCHEDULER_ENABLED`)
  - Earlier chats, where the assistant can search the user's own earlier chats of the same project (`EARLIER_CHATS_ENABLED`). It works only in driver mode. Its switch was turned on for the live service on 26 December 2026
  - Web search (`WEB_SEARCH_ENABLED`), also only in driver mode
  - Reading a document back from Google Drive when its file is not on the platform's disk (`SOURCE_READS_ENABLED`)
  - Progress from site photos (`PHOTO_PROGRESS_ENABLED`)
- **Digital twin sync** prepares a payload and sends it nowhere (`sync_status: "prepared_not_pushed"`).
- **On-premise install** is not runnable yet: see [deploy/onprem/README.md](deploy/onprem/README.md).
- **`scripts/test_matrix.py`**, the old "run what CI runs" script, stops with an error because the CI workflow it reads has changed. Use `scripts/before_push.py` or the commands under Tests.

---

## Run it locally

Needs Python 3.11 (`.python-version`) and Node 20. For OCR and old Word files also install the system packages in [Aptfile](Aptfile).

### 1. Backend

```bash
git clone https://github.com/bopoadz-del/the-shovel.git
cd the-shovel

python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-rag.txt   # large: installs torch

cp .env.example .env
```

Edit `.env` before the first start:

- Set `SECRET_KEY`. The app refuses to start without it.
- Empty `DATABASE_URL` and `REDIS_URL`. The template holds example addresses that do not exist. With them empty the app uses a local SQLite file under `DATA_DIR` and in-process sessions.
- Set `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY` if you want model answers. Without a key, sign-in, projects and uploads still work, but chat cannot answer.
- Keep `ENV=development` for local use. In that mode anyone can register, and with no mail settings a new account is confirmed without an email. In production, registration is closed unless `ALLOW_OPEN_REGISTRATION` is on; on the live service it was off when last read, on 26 December 2026.

```bash
uvicorn app.main:app --reload    # or ./start-local.sh
curl http://localhost:8000/health
```

The API reference is at `http://localhost:8000/docs`.

The default search model is `BAAI/bge-small-en-v1.5` (384 dimensions). It needs `sentence-transformers`, which is why `requirements-rag.txt` is in the steps, and it is downloaded from Hugging Face on first use. To avoid the large install, skip that file and set `RAG_EMBEDDING_MODEL=minishlab/potion-base-8M` in `.env`. Documents must be searched with the same model they were indexed with.

### 2. Frontend

The built UI is not in git. Without it, `/` shows a short "Frontend build not present" page and the API still works.

```bash
cd frontend
npm ci
npm run build                    # writes frontend/dist
```

Restart the backend and open `http://localhost:8000`. For hot reload see [frontend/README.md](frontend/README.md).

### Or with Docker

This starts Postgres, Redis, the app and a worker. The image build needs the photo model file, which is a release asset, so the GitHub CLI (`gh`) must be installed and signed in.

```bash
python scripts/fetch_model.py --image
export SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
docker compose up -d
curl http://localhost:8000/livez
```

For real use, also make a `.env` from `.env.example` first. Compose reads it, and sets the database and Redis addresses itself. Without a `.env` the app starts, but registration is closed, there is no model key, and only the generic blocks load.

CI starts the same stack on a fresh clone without a `.env` (job `compose-health` in [docker-publish.yml](.github/workflows/docker-publish.yml)).

---

## Tests

```bash
pip install pytest-timeout pytest-xdist

python -m pytest tests/e2e/ -q        # start here: boot, auth, citation, isolation, drawings

# one CI profile, the full construction platform
ENV=testing CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction RAG_EMBEDDING_MODEL=fake \
  python -m pytest tests/ --ignore=tests/browser -q -n auto --dist loadfile -m "not serial"
```

CI runs the suite in two profiles: `virgin` (`CEREBRUM_VIRGIN=true`, generic blocks only) and `production-like` (the command above). It also runs it on Postgres 16. Some tests run in only one profile. The suite is large: each profile is split over three machines, and at the end of December 2026 each part took about 15 to 30 minutes.

A pull request runs the tests its change can reach. A push to `main` runs all of them. A change to documents only (Markdown, `docs/`) skips them when no test and no code reads the changed files (`scripts/affected_tests_pick.py`). A file named `README.md` counts as read, because some tests name a file of that name.

Before a push, one command runs the checks a pull request most often fails on, in both profiles. It needs the packages of `requirements.txt` on Python 3.11:

```bash
python scripts/before_push.py            # --no-mutants leaves out the slowest step
```

Checks that need no install and take seconds:

```bash
python scripts/audit_stubs.py           # no unregistered empty function
python scripts/scan_exception_pass.py   # no silent except, no new silent empty return
python scripts/scan_hardwiring.py       # no new per-case rule in app/
python scripts/scan_repo_hygiene.py     # no documents, data or model files in git
```

`scripts/scan_secrets.py` needs the private pattern list in `SECRET_SCAN_PATTERNS`. Without it the script refuses to run, which is intended.

Checks required to merge into `main`, as set on 1 January 2027:

| Check | What it enforces |
|---|---|
| `test (virgin)`, `test (production-like)`, `test-postgres` (four parts), `test-timing` | The suite; at least 50% of changed lines covered on a pull request; a 25% total floor on `main` |
| `ruff` | No undefined name and no silent `except: pass` in `app/`. Other ruff findings are only reported |
| `eslint` | Frontend lint errors, and the frontend unit tests |
| `integrity`, `client-pattern scan` | The scripts above, plus the secret scan |
| `gitleaks`, `pip-audit`, `build` | No credential in the tree, known vulnerabilities in `requirements.txt`, and the Docker image builds. On a pull request the last two only do their work when the requirements, or an input of the image, changed |

`mutation-gate`, `pr-quality` and `fast` also run on pull requests but are not in the required list. Read [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before changing code. The first rule there is no hardwiring: a failing case is never fixed by name.

---

## How it fits together

```
React app (frontend/)
   |  POST /v1/agents/project-assistant/chat/stream   (server-sent events)
FastAPI app (app/main.py, app/routers/)
   |-- agent runtime        app/agents/runtime.py, configs in app/agents/configs/*.md
   |-- blocks               app/blocks/, construction kit in app/containers/construction/
   |-- calculators          app/lib/
   |-- document search      app/core/rag/
   |-- Postgres + pgvector (SQLite when DATABASE_URL is empty)
   |-- document files under DATA_DIR
   `-- model provider       DeepSeek, or OpenRouter
```

- **Search** merges vector and full-text results with Reciprocal Rank Fusion (`app/core/rag/vector_store.py`), then ranks and filters them by project (`app/core/rag/retriever.py`). Outside driver mode, any chat turn inside a project is given document context, whichever agent answers, and matches below `RAG_CONFIDENCE_THRESHOLD` (0.4) are normally dropped. In driver mode nothing is given in advance: the model searches with a tool.
- **Model** is chosen by `LLM_PROVIDER`: `deepseek` (also the default for an empty or unknown value) or `openrouter`. `LLM_FALLBACK_PROVIDER` names the other one for outages. OpenAI, Kimi, Groq and Ollama are no longer supported, although `.env.example` and some older docs still mention them.
- **Discipline kernels** (planning, commercial, contracts, procurement, quality, quantities, safety, design) are in `app/agents/manifests/`. Outside driver mode a router picks one, and it is always on. In driver mode the model picks.

### Main folders

| Path | Contents |
|---|---|
| `app/` | Backend |
| `frontend/` | React app |
| `alembic/` | Database migrations; `entrypoint.sh` runs them at container start on Postgres |
| `catalogue/`, `catalogue_packs/` | One file per formula, kernel, knowledge entry and search tool; hints and packs for driver mode |
| `config/` | Document types, rate card, model prices and other tables |
| `config/not_offered.yaml` | What the platform holds but does not offer to the model, each with the reason |
| `scripts/` | CI checks, ingest, evaluation and operations scripts |
| `tests/` | Test suite and fixtures |
| `deploy/` | Deployment notes and Dockerfiles, see [deploy/README.md](deploy/README.md) |
| `docs/` | Decisions, limits, plans. Many files are dated snapshots |

### Main API routes

- Chat: `POST /v1/agents/{name}/chat` and `/chat/stream`; `POST /v1/chat/stream`
- Projects: `/v1/projects`, with `/documents`, `/documents/search`, `/conversations`, `/memory` and `/audit` under each project
- Exports: `/v1/projects/{id}/export/...` (schedule, cost BOQ, cost schedule, earned value), `/v1/projects/{id}/price-boq`
- Google Drive: `/v1/projects/{id}/drive/index-folder`, `/drive/import`
- Switched features: `/v1/features`. `/v1/timed-actions` (the Scheduler) answers only while its switch is on
- Admin role only: `/v1/admin/...`
- Health: `/livez` (process only), `/health` (always 200, with details), `/ready` (503 when it should not take traffic), `/metrics` (Prometheus counters)

The full list is in `/docs` on a running copy.

---

## Construction knowledge base

General construction rules, in [app/knowledge/construction_kb.json](app/knowledge/construction_kb.json) with a readable copy in [docs/knowledge/construction_kb.md](docs/knowledge/construction_kb.md). They cover concrete, buildings, roads and earthworks, and procurement. Each entry has a credibility tier and a provenance record, and none is tied to a project.

`app/blocks/_knowledge.py` loads, searches and evaluates them. The `construction_advisor` block answers questions from them. To add a rule, edit the JSON, keep it general (`provenance.project` stays null), and run `pytest tests/test_construction_kb.py`.

---

## Configuration

[.env.example](.env.example) explains the main variables. It does not list every variable the code reads, and some of its comments are out of date. The ones that matter most:

- Required: `SECRET_KEY`. With `ENV=production` also `DATABASE_URL`, `DATA_ENCRYPTION_KEY`, `CEREBRUM_VIRGIN=false` and `CEREBRUM_DOMAIN_KITS=construction`. The app refuses to start without them.
- Model: `LLM_PROVIDER`, `LLM_FALLBACK_PROVIDER`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`
- Storage: `DATA_DIR`, `DOCUMENT_BYTE_STORE`, `DOCUMENT_STORE_ROOT`, `REQUIRE_DURABLE_DOCUMENT_STORE`, `REDIS_URL`. `DATA_ENCRYPTION_KEY` turns on encryption of uploaded files.
- Accounts and mail: `BOOTSTRAP_USER_EMAIL`, `BOOTSTRAP_USER_PASSWORD`, `CEREBRUM_MASTER_KEY`, `RESEND_API_KEY`, `EMAIL_FROM`, `SUPPORT_EMAIL`, `PUBLIC_BASE_URL`, `ALLOW_OPEN_REGISTRATION`

---

## More documents

- [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md), [docs/KNOWN_INCOMPLETE.md](docs/KNOWN_INCOMPLETE.md): what is weak or missing
- [deploy/aws/README.md](deploy/aws/README.md), [deploy/ECS_ROLLBACK.md](deploy/ECS_ROLLBACK.md): the live deployment
- [docs/RESTORE_DRILL_20261115.md](docs/RESTORE_DRILL_20261115.md): the last database restore test in the repo
- [SECURITY.md](SECURITY.md): how to report a vulnerability
- [deploy/PILOT.md](deploy/PILOT.md) and [docs/backup-and-recovery.md](docs/backup-and-recovery.md) describe the earlier host, not AWS. Do not use them as current instructions.

This product was built before the block library (cerebrum-blocks) and the platform generator (CerebrumDev.ai), and is not generated by them.

## Licence

MIT, see [LICENSE](LICENSE). Credits for third-party texts are in [NOTICE](NOTICE).
