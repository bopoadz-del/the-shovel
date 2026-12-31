## Summary

The site log on the project's page: its switch, link and QR code, the phones that write to it, and what they wrote. This is 2 of 3 of the site log.

## ACCEPTANCE

- Off: nothing of it is shown or asked for.
- Who may change it sees the switch, the link, the QR code, "New link", and the phones with Block or Unblock and the full number.
- Who may not sees no switch, link or phones, and sees the entries with the sender's name and the number's last four digits.
- `cd frontend && node --test src/project/SiteLogPanel.visible.test.mjs` passes with 13 cases.

## Test plan

- [x] The commands above, both profiles
- [x] Frontend tests, type check, lint and build
- [x] Mutation gate on the changed functions: @@GATE@@
- [x] `python scripts/before_push.py --base origin/work/whatsapp`: @@BP@@

## RECEIPT

@@SIZE@@. No migration. Shown only while the site log is on. Rollback: revert this commit.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SDFTLkdMfbMxMo8jgCC85g
