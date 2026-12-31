# WhatsApp and the site log: where it stopped

Not for merging. Delete this branch when the work is finished.

In `work/whatsapp`: #1139, #1138, #1140, #1141.

#1141 went in with GRADE FAIL on two points and 10 checks still running. The fix is
the last commit of `feat/whatsapp-5a-what-is-kept` (eb9cf9a4): 86 cases pass in the
virgin profile, on SQLite and PostgreSQL. Its before_push and mutation gate were
stopped before the end. It goes first, as its own pull request.

Then, each branch holding the ones before it:

| Order | Branch | Description |
|---|---|---|
| 5b | feat/whatsapp-5b-connect-a-phone | b5bf.md |
| 6a | feat/whatsapp-6a-its-projects | b6af.md |
| 6b-1 | feat/whatsapp-6b1-send-an-answer | b6b1f.md |
| 6b-2 | feat/whatsapp-6b-ask-from-the-phone | b6b2f.md |
| 6c | feat/whatsapp-6c-stop-new-chat-cards | b6cf.md |
| 6d | feat/whatsapp-6d-interrupted | b6df.md |
| 8 | feat/whatsapp-8-where-it-went | b8f.md |
| 7 | feat/whatsapp-7-timed-results | b7f.md |
| site log 1, 2, 3 | feat/site-log-1, -2, -3 | bs1.md, bs2.md, bs3.md |

Open for each: the tests of all later parts again on the fix, the mutation gate,
before_push, migration up, down and up where there is one, `@@...@@` in the
description filled in, the case counts looked at again.
The scripts hold paths of the machine they ran on.
