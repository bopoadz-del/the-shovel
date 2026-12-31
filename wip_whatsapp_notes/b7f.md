## Summary

A timed question's result also goes to the user's phone, when they choose that for the item. This is number 7 of the cut listed in full in #1137.

- The choice is made on the page or in the chat, with the same confirm step.
- An item that was removed, stopped or no longer sends there sends nothing.

## ACCEPTANCE

- For each timed question the user may choose their connected phone, on the page or in the chat, with the same confirm step, which names the phone.
- Only a finished run of an item with the phone chosen is sent, once. A removed, stopped or paused item, or one that no longer sends there, sends nothing.
- An item whose phone is gone says so and can be changed.
- With WhatsApp off the choice is neither offered nor told to the model, and an item's stored choice is kept and not used.
- Items and cards from before this change work as they did. A change that names no phone leaves the item's own as it is; one whose card promised a phone that is gone does not start.
- Migration `0050` goes up, down and up on PostgreSQL and only adds a column.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_timed_results_on_the_phone.py -q` passes with 53 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_timed_actions.py -q` passes with 178 cases.
- `cd frontend && node --test src/project/timedActions.test.mjs src/account/WhatsApp.visible.test.mjs` passes.

## Test plan

- [x] `tests/test_timed_results_on_the_phone.py`, both profiles
- [x] Migration `0050` up, down and up again on PostgreSQL
- [x] Frontend lint, build and tests
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. Migration `0050`. Behind `SCHEDULER_ENABLED` and `WHATSAPP_ENABLED`, both off. Rollback: revert this commit.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
