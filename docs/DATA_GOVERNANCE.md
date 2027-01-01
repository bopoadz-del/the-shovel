# Data Governance

How The Fork handles client documents — Roadmap V2 · Epic 6.

This document describes actual, implemented behaviour. It is kept honest: it
does not claim controls that are not in the code.

## What is stored, and where

| Data | Location | Notes |
|------|----------|-------|
| Uploaded documents | `DATA_DIR` (default `./data`) | Original files, UUID-prefixed |
| App persistence (users, projects, RAG, etc.) | `DATABASE_URL` when set (PostgreSQL + pgvector), else `DATA_DIR/the_fork.db` (SQLite) | Unified schema via Alembic migration 0001 |
| Custom document types | `DATA_DIR/custom_document_types.json` | |
| Audit log | `DATA_DIR/audit.log` | Append-only JSONL |

When `DATABASE_URL` points at managed Postgres, relational data leaves the app
host; uploaded document **files** still live under `DATA_DIR` unless you mount
object storage separately. There is no third-party data processor for chat
inference beyond the LLM providers you configure.

What a block sends off the platform for a user is recorded in the `deliveries`
table: ids, counts, a state and a reason code, never contents. A row goes with
its user or its project.

WhatsApp keeps, and the hourly clean-up removes the old rows of whether it is
on or off:

| Table | What it holds | How long |
|-------|---------------|----------|
| `whatsapp_links` | The one phone a user connected: Meta's id of the person, the number encrypted, its last four digits, the project and chat it asks in | Until it is disconnected; one that was not finished, until the next hourly clean-up after its code ran out |
| `whatsapp_projects` | Which projects may go there, who allowed it and when | Until it is withdrawn |
| `whatsapp_inbound` | One row for each message, by Meta's id of it hashed with a key: the id itself can be read back to the number. A connected user's words are encrypted and cleared once they are stored in the chat; an unknown sender's words are never stored, and the address for the fixed reply goes once the reply went or was refused | 30 days |
| `whatsapp_strangers` | That an unknown sender got the fixed reply that day: Meta's id, hashed with a key | 30 days |
| `site_logs` | Which projects take messages from site, who opened it and when, and the code of the project's link, encrypted | Until it is closed |
| `site_senders` | A phone that writes or wrote to a project's site log, with no account: Meta's id of the person, their WhatsApp name and number encrypted, the number's last four digits. The project's owner and admins see the number | With the project |
| `site_entries` | What that person sent, encrypted, with when it was sent. Read by everyone who can open the project, and by the model in that project's chats | With the project |

The hourly clean-up removes the old rows whether the block is on or off.
Questions from WhatsApp are kept out of the answer dataset, the learning
records and the training rows.

A site log (`SITE_LOG_ENABLED`) takes in what people who are not users of the
platform send. Nothing is sent back to them: no reply, and nothing of the
project. That their name and number are kept with each message is for the
project to say where it shares the link.

## Encryption at rest

Uploaded document files in `DATA_DIR` can be encrypted at rest with symmetric
encryption (Fernet — AES-128-CBC with an HMAC-SHA256 authentication tag).

- **Opt-in via `DATA_ENCRYPTION_KEY`.** Set this env var to a valid Fernet key
  to enable encryption. Generate one with:
  `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`
- **When the key is set**, every newly uploaded document (`POST /v1/upload`,
  `POST /v1/projects/{id}/documents`, `POST /ingest`, `POST /ingest-via-block`)
  is written to disk as ciphertext. Reads (OCR, PDF text extraction, the
  document engine) transparently decrypt to a short-lived temp file that is
  removed immediately after processing.
- **When the key is unset**, encryption is off and files are stored in the
  clear — this is the default and matches the platform's original behaviour.
- **Backward compatible.** Files written before encryption was enabled stay
  readable: the reader detects whether a file on disk is actually a Fernet
  token and passes legacy plaintext files through untouched. Enabling the key
  does **not** retroactively encrypt or break existing files.
- **Scope.** Encryption covers document *files*. The SQLite metadata DB
  (`projects.db`), `audit.log`, and `custom_document_types.json` are not
  encrypted by this feature.
- **Key custody.** The key is held only in the `DATA_ENCRYPTION_KEY`
  environment variable. If it is lost, encrypted documents cannot be
  recovered. Store and rotate it outside the application.

## Retention

- Default: documents are kept **indefinitely**.
- Set `DATA_RETENTION_DAYS=<n>` to enable a retention window.
- `POST /v1/governance/purge` deletes documents (record, index entry **and**
  files) older than that window, one audit entry each. A workbook the platform
  made out of such a document goes with it, whatever its own age. Run it on a schedule (cron) to enforce retention.
- `GET /v1/governance` reports the current data directory and retention setting.

## Deletion on request

- `DELETE /v1/projects/{id}` **archives** the project. It leaves every list,
  chat and search; its records, index and files all stay on the server, and an
  admin can restore it (`POST /v1/admin/projects/{id}/restore`).
- `POST /v1/admin/projects/{id}/purge` (admin only; the button is under
  "Archived projects" on the Admin page) **permanently removes** an archived
  project:
  - its files: uploaded and generated documents, chat attachments, preview
    copies, working copies of bill readings, staged schedules, the project
    memory ledger, the answer dataset and training files;
  - its index and search chunks;
  - its rows: documents, facts, chats and messages, notes, workflows,
    learning records, and the project itself;
  - its entries in the shared trace, retrieval and learning files.

  The answer and the audit entry `project.purged` give the counts. A file that
  a document of another project still uses is kept and counted
  (`files_kept_in_use`). A file that could not be removed is named in
  `files_not_removed` with the reason. The master corpus and the
  general-knowledge layers cannot be purged.
- `DELETE /v1/projects/{id}/documents/{doc_id}` removes one document: its
  record, its index entry, its file, the copies made from it, and any document
  the platform made out of it (the workbook derived from a bill). A file that
  could not be removed is named in `files_not_removed`; one that another
  document uses stays and is counted in `files_kept_in_use`.
- An export is rendered into a temporary file, which is removed once it was
  sent. An export of a chat, and a cost workbook an admin exports with indexing
  on, is also kept as a document of the chat or the project, and goes with it.
- A permanent delete is refused (503) while the document storage cannot be
  read, so no record is dropped for a file that was not seen.
- Not removed by any of these: the audit log (it names documents and is the
  record of the deletion), the server's own running logs, originals kept in Google Drive or Aconex,
  the working session of `POST /v1/project/ask` (it expires by itself, after 4
  hours unless `SESSION_TTL_SECONDS` says otherwise),
  schedule workbooks a workflow step wrote to the server's temporary folder
  (they go when the server is replaced, at the latest on the next deploy), and storage or database backups, which expire on their own schedule.
- `DELETE /v1/projects/{id}/memory/{key}` forgets a single stored fact.

## Audit trail

Every create/upload/delete/purge is appended to `DATA_DIR/audit.log` with a UTC
timestamp. A purged project's entries stay. Read it per project via `GET /v1/projects/{id}/audit`. The log is
append-only — entries are never rewritten.

## Confidentiality

- All `/v1/*` endpoints require an API key (`Authorization: Bearer <key>`).
- The `$CEREBRUM_DEV_KEY` development key works **only** in development/test
  environments — it is rejected when `ENV` is production.
- Project memory is scoped to a single project; facts never leak across
  projects.

## Known limitations (not yet implemented)

- No per-user access control beyond the API key (no row-level ownership).
- On the Render free tier there is no persistent disk — data placed in a temp
  directory does not survive a redeploy. Use a persistent volume for real data.
