## Summary

A project's owner opens the project's site log and gets a link. Anyone who opens it in WhatsApp and sends its message writes to that project from then on, with no account. This is the server, 1 of 3 of the site log.

## ACCEPTANCE

- Off by default: `SITE_LOG_ENABLED`, on only while WhatsApp is on. Either switch off: its routes answer 404 and nothing is logged.
- The owner's `PUT /v1/projects/{id}/site-log {"open": true}` returns a wa.me link whose text is "Site log SITE-XXXX-XXXX", and the same link as an SVG QR code.
- A phone with no account that sends that text is told once, with the project's name and a Leave button. Each text after it is one entry, encrypted, and gets "Logged.". The same Meta message twice is one entry and one reply.
- Blocked, left, a closed log, the old link after a new one, a wrong code: nothing is logged and the phone is an unknown sender.
- A phone writes to one project at a time. `SITE_LOG_MAX_A_DAY` entries a day for one phone, told once. What is not text is not logged and the phone is told. A message that comes days late is logged under when it was sent and gets no reply.
- A phone connected to an account that sends a site code is told so, joins nothing, and its next text is still asked as a question.
- Who cannot open the project gets 404 on every route. Only the owner, or an admin who can open it, opens, closes, relinks, blocks.
- Nothing is asked of the model when a message comes in.
- Migration `0051` goes up, down and up on PostgreSQL (0049 and 0050 are taken by numbers 5a and 7). A project removed for good takes its site log with it.
- `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_projects_site_log.py -q` passes with 34 cases. The WhatsApp tests of part 3 still pass.

## Test plan

- [x] The commands above, both profiles
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@

## RECEIPT

@@SIZE@@. Migration `0051`. Behind `SITE_LOG_ENABLED` and `WHATSAPP_ENABLED`, both off. `segno` is added to the compiled requirements. Rollback: revert this commit.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
