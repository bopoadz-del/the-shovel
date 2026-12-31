## Summary

Stop, a new chat, and the confirm step, each by a button on the phone. The confirm step is the page's own. This is number 6c of the cut listed in full in #1137.

## ACCEPTANCE

- Stop ends the question it names and no other, also not one the user asks on the page in the same chat, from the moment it can be pressed, and also while it waits.
- "New chat" opens a chat in the chosen project, and what is written after it goes there.
- A step that waits for the user's yes is shown whole on the phone with its buttons. One that cannot be shown whole gets no buttons and says that it waits on the page. One that was to be shown when its process died is shown by the next one, once.
- A press is the page's own confirm step: once, only by the user it belongs to, only while it still waits.
- Another user's phone cannot press it.
- "Not me" takes the phone off at any time.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_buttons_on_the_phone.py -q` passes with 61 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.

## Test plan

- [x] `tests/test_buttons_on_the_phone.py`, both profiles
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Behind `WHATSAPP_ENABLED`, off. Rollback: revert this commit.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
