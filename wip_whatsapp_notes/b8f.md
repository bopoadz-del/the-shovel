## Summary

The page shows where each answer went and how it ended, and sends one again when the user presses. This is number 8 of the cut listed in full in #1137.

## ACCEPTANCE

- The page shows under an answer whether it was sent to the phone, arrived, was read or failed, in words, also for an answer asked for on the phone that lands while the chat is open. It reads again while more may come, slower each time, and then stops.
- "Send again" is offered only where the server would take the press now, and sends once for a press.
- A user reads their own rows and no others.
- Off by default: with `WHATSAPP_ENABLED` false, or one of its seven settings empty, the page asks for nothing and shows nothing, and the routes answer 404.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_phones_routes.py -q` passes with 53 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `cd frontend && node --test src/chat/deliveries.test.mjs src/chat/blocks.test.mjs src/account/WhatsApp.visible.test.mjs` passes.

## Test plan

- [x] Route tests in both profiles, including another user's rows
- [x] Frontend lint, build and tests
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Shown only while a block that sends is on. Rollback: revert this commit.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
