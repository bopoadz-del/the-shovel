"""Provenance trail of the answer being written in this task.

Every assistant answer carries a record of where each of its figures and
facts came from -- user input, project document (doc and page), general
knowledge (doc and page), or calculator (formula and inputs). The record is
built by ``app.agents.citation_provenance.figure_provenance`` from the turn's
evidence objects, streamed on the end event, and stored with the message.

This module only holds the source-kind vocabulary and the per-task slot the
message store reads; it decides nothing.
"""
from __future__ import annotations

import contextvars
from typing import Optional

SOURCE_USER = "user_input"
SOURCE_PROJECT = "project_document"
SOURCE_GENERAL = "general_knowledge"
SOURCE_CALCULATOR = "calculator"
#: A figure of a tool registered ``own_working``: code the model wrote for this
#: ask worked it out. No checked calculator did, and the reader is told so.
SOURCE_OWN = "own_working"
OWN_LABEL = "own working"
#: A figure the user told in an earlier chat, read back this turn from a
#: project note that the note itself marks as told by the user. Never a
#: verified source: shown with what it is, as a document figure is shown
#: with its document.
SOURCE_USER_NOTE = "user_note"
USER_NOTE_LABEL = "Told by the user, from the project notes"
#: A figure the model read off a page it was shown as an image this turn, the
#: answer citing that document and that page. Code showed the page and never
#: read it: the figure is not checked against the page's text.
SOURCE_PAGE_IMAGE = "page_image"

#: What is written beside a figure of an answer, for display only. A mark never
#: changes, hides or holds back the figure; the reader decides. A figure with
#: a document or the user's own digits behind it needs no words.
FLAG_TRACES = "traces to {}"
#: The step holds the number with the other sign.
FLAG_OTHER_SIGN = "traces to {}, which holds {}"
#: The user's, as the working says, but not written in these digits
#: ("half a metre" for 0.5 m).
FLAG_IN_WORDS = "from your message, not written there in these digits"
#: The source the working names was not read, or does not hold the figure.
FLAG_NOT_THERE = "the working says: {}; not found there"
FLAG_NONE = "no source found"
#: Read from a page shown as an image (``SOURCE_PAGE_IMAGE``).
FLAG_PAGE_IMAGE = "read from the page as an image; not checked against its text"

#: Provenance of the answer just finished in this task (read by the message
#: store so the record is saved with the assistant message).
LAST_PROVENANCE: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "provenance_trail_last", default=None,
)
