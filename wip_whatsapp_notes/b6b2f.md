## Summary

Ask from the phone and read the answer there. The question goes through the same door as one from the page, as the same user. This is number 6b-2 of the cut listed in full in #1137.

- One question at a time for each phone, in the order they came. The daily spending limit is asked first.
- If the server stops half way, the chat is read first: an answer that is there is sent, and nothing is paid for twice.
- The Scheduler now puts its questions through the same small helper (`app/core/ask.py`). A run whose ending is not known counts as stopped.
- What was asked over a phone is not kept to learn from.

## ACCEPTANCE

- A text from a connected phone is asked in its project's chat as that user, through the same door as a question on the page, and the answer goes to the phone.
- The same Meta message three times is one question and one answer. Two users at once stay apart.
- One question at a time for each phone, in the order they came, and never more turns at once than `WHATSAPP_MAX_TURNS`, counted across all server processes.
- The daily spending limit is asked before anything is paid for.
- After a process died the chat is read first: an answer that is there is sent and nothing is paid for twice.
- A phone or project taken away while the question runs keeps its answer from the phone. A chat that is cleared or deleted stops its question within seconds, and the phone is told.
- What is asked from a phone is never kept to learn from.
- The Scheduler puts its questions through the same helper, and its own tests still pass.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_question_from_the_phone.py -q` passes with 115 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_timed_runner.py -q` passes.

## Test plan

- [x] `tests/test_a_question_from_the_phone.py` and `tests/test_timed_runner.py`, both profiles
- [x] Frontend lint, build and tests
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Behind `WHATSAPP_ENABLED`, off. Rollback: revert this commit. More than half is tests.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
