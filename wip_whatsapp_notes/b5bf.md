## Summary

Connect a phone to an account on WhatsApp. Off by default: `WHATSAPP_ENABLED` and the seven settings it needs are all empty, and it never runs on premise. This is number 5b of the cut listed in full in #1137.

- The user gets a code on the account page, sends it from the phone, and says yes on both sides. An unknown sender gets one fixed reply a day and nothing else.
- Meta's calls are accepted only with a valid signature, and are stored before they are answered.
- With the switch off there is no route, no loop and no panel.

## ACCEPTANCE

- Off by default: with `WHATSAPP_ENABLED` false, or one of its seven settings empty, its routes answer 404, no loop runs and the page shows nothing. It is never on on premise.
- The page gives a code. The phone that sends it is connected only after a yes on the phone and a yes on the page.
- Only what Meta signed for our number is stored, and it is stored before it is answered. What cannot be stored is answered so that Meta sends it again.
- An unknown sender gets one fixed reply a day and nothing of theirs is kept. All unknown senders together have a daily limit.
- A changed number or password suspends the phone.
- No log line holds words, a number or a token.
- At this step a connected phone's message is answered in words only: no question is asked of the model.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_connecting_a_phone.py tests/test_a_phones_routes.py -q` passes with 64 + 38 = 102 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `cd frontend && node --test src/account/WhatsApp.visible.test.mjs src/account/whatsapp.test.mjs` passes.

## Test plan

- [x] `tests/test_connecting_a_phone.py` and `tests/test_a_phones_routes.py`, both profiles, against a stand-in for Meta on the test machine
- [x] Frontend lint, build and tests
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

24 files, 1,880 added, 52 removed. No migration. Switch `WHATSAPP_ENABLED`, off. Rollback: revert this commit. It is above 1,000 lines because the page, the routes and the loop only make sense together; 1,012 of the added lines are tests and what they share.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
