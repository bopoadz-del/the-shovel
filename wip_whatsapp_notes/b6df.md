## Summary

A question from a phone that the server was interrupted in is read back: an answer that is there is sent, else the phone is asked, with a button, whether to ask it again. This is number 6d of the cut listed in full in #1137.

## ACCEPTANCE

- A question whose process died is read back from its chat. An answer that is there is sent, and nothing is asked again.
- With no answer there, the phone is asked with a button whether to ask it again. That goes a second time only when Meta refused it. Nothing is paid for before the press.
- An answer that came after all is sent when the button is pressed, in place of a second question.
- Two equal questions are two.
- A cleared or deleted chat leaves no word of it, also before it was read back, and the phone is asked only while it is connected, its project still open to it and its 24 hours not over.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_question_that_was_interrupted.py -q` passes with 34 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.

## Test plan

- [x] `tests/test_a_question_that_was_interrupted.py`, both profiles
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Behind `WHATSAPP_ENABLED`, off. Rollback: revert this commit.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
