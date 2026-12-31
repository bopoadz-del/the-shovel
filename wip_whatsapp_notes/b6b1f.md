## Summary

Send a stored answer to its user's phone, once. This is number 6b-1 of the cut listed in full in #1137.

- The answer is cut into numbered messages; a long one goes as its opening and a Word file. It ends with its sources, its project and a link to the chat.
- Every message is written down before it goes. Two processes, a crash half way or a repeated report never send one twice.
- Before each message it is asked again whether the user, the project and the phone still allow it.
- More than 24 hours after the phone's last message only the approved notice goes, and it holds nothing of the project.

## ACCEPTANCE

- An answer goes as numbered messages with every figure it has and no other, and ends with its sources, its project and a link to the chat. A long one goes as its opening and a Word file with the whole.
- Each message is written down before it goes. Two processes, a process killed half way, and reports in any order send nothing twice.
- Before each message it is asked again whether the user, the project and the phone still allow it; if not, the rest stops.
- More than 24 hours after the phone's last message only the approved notice goes, once, and it holds nothing of the project. The answer is then recorded as not sent, so that it can be sent once the phone has written again.
- What waited too long is closed and never sent. A lost reply is not sent again by itself.
- The link in a message opens the chat it names, also after signing in.
- No question is asked from the phone yet; that is the next part.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_an_answer_to_the_phone.py -q` passes with 93 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.
- `cd frontend && node --test src/auth/signInReturn.visible.test.mjs src/chat/chatLink.visible.test.mjs src/lib/returnPath.test.mjs` passes.

## Test plan

- [x] `tests/test_an_answer_to_the_phone.py`, both profiles, against a stand-in for Meta on the test machine
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@
- [ ] CI green

## RECEIPT

@@SIZE@@. No migration. Behind `WHATSAPP_ENABLED`, off. Rollback: revert this commit. More than half is tests.


🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
