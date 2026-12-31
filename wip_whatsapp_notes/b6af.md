## Summary

Which projects a phone may ask in. The owner of a project allows it on the project's page; the user chooses one of those, on the page or by a button on the phone. No project is allowed until its owner says so. This is number 6a of the cut listed in full in #1137.

## ACCEPTANCE

- Only the project's owner, or an admin who can open it, allows a project; no project is allowed by default. Who cannot open the project gets 404.
- The user chooses, on the page or by a button on the phone, one of the allowed projects they can open. Another is refused.
- A project that is no longer allowed or open is not asked in, and the phone is offered the others.
- A phone can be taken off by its own "Not me" button.
- Off by default: with `WHATSAPP_ENABLED` false, or one of its seven settings empty, nothing of it is shown and its routes answer 404.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_phones_projects.py tests/test_a_phones_routes.py -q` passes with 21 + 41 = 62 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `cd frontend && node --test src/account/WhatsApp.visible.test.mjs` passes.

## Test plan

- [x] `tests/test_a_phones_projects.py`, both profiles
- [x] Frontend lint, build and tests
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Behind `WHATSAPP_ENABLED`, off. Rollback: revert this commit.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
