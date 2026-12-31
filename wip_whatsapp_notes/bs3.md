## Summary

The model can read a project's site log, and says that it is reported and not verified. This is 3 of 3 of the site log.

## ACCEPTANCE

- `read_site_log` is offered only while the block is on. It returns each entry's time on the user's clock, the sender's name, the number's last four digits and the words, with "Not verified".
- An answer that used it ends "Reported from site, not verified: Site log" and never "Calculated with".
- A turn is told in one line that the project has a site log, only when it has entries, and never an entry's words.
- It adds 4 cases to `tests/test_a_projects_site_log.py`, which then has 38. `ENV=testing RAG_EMBEDDING_MODEL=fake CEREBRUM_VIRGIN=true python -m pytest tests/test_a_projects_site_log.py -q` passes with 38 cases, and so does the same command with `CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`.

## Test plan

- [x] The commands above, both profiles
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@

## RECEIPT

@@SIZE@@. No migration. Offered only while the site log is on. Rollback: revert this commit.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
