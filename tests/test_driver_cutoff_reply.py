"""A reply the provider cut off never leaves as the final answer.

When the provider's own finish reason says the reply did not end normally
(``finish_reason=length``, a content filter, any abnormal finish), whatever
already streamed stays, one plain platform line says the reply was cut
short, and the end event says ``complete: false`` (the trace and the
DRIVER_TURN log say ``withheld``). A short cut-off reply keeps the existing
withhold: the incomplete line stands in and the cut-short line is NOT added
on top. A reply that ended normally -- or whose provider reported no reason
at all -- is untouched.

Every turn goes through the real HTTP route with the model stubbed at its
last hop (``llm_client.provider_stream``). Invented words only; two inputs
per decision.
"""
from __future__ import annotations

import inspect

import pytest

from app.agents.core import computed_answer
from app.agents.driver import loop
from tests.test_driver_end_agrees_with_words import _turn, text_reply, tool_reply

EN_CUT = computed_answer.LABELS["en"]["cut_short"]
AR_CUT = computed_answer.LABELS["ar"]["cut_short"]
EN_INCOMPLETE = computed_answer.LABELS["en"]["incomplete"].split("{why}")[0]  # then the reason
AR_INCOMPLETE = computed_answer.LABELS["ar"]["incomplete"].split("{why}")[0]  # then the reason

#: Longer than computed_answer.SHORT_REPLY_CHARS, no figures and no
#: citation-like words, so the exit check leaves them as written.
LONG_EN_1 = ("The plank rows run along the north bay and the joist rows follow "
             "the same spacing throughout the frame as drawn.")
LONG_EN_2 = ("Larch boards arrive in three bundles and each bundle is checked "
             "against the delivery note at the gate before stacking.")
LONG_AR = "تصل ألواح الصرح في ثلاث حزم ويجري فحص كل حزمة عند البوابة قبل التخزين في الساحة."


# -- the one decision ----------------------------------------------------------

@pytest.mark.parametrize("finish,expect", [
    ("length", True),
    ("content_filter", True),
    ("tool_calls", True),
    ("stop", False),
    ("", False),
    (computed_answer.UNREPORTED_FINISH, False),  # no reason given is not a cut
])
def test_cut_short_reads_the_providers_reason_only(finish, expect):
    assert computed_answer.cut_short(finish) is expect


def test_the_route_under_test_is_the_drivers_stream():
    # Every turn below goes through POST /v1/chat/stream with DRIVER_MODE
    # request: loop.stream is the generator that serves it.
    assert inspect.isasyncgenfunction(loop.stream)


@pytest.mark.parametrize("lang", sorted(computed_answer.LABELS))
def test_every_language_words_the_cut_short_line(lang):
    lab = computed_answer.LABELS[lang]
    assert lab["cut_short"].strip()
    assert lab["cut_short"] != lab["incomplete"]  # two different facts


# -- through the route ----------------------------------------------------------

@pytest.mark.parametrize("user,reply,finish,line,opening", [
    ("How are the plank rows laid out?", LONG_EN_1, "length", EN_CUT, "The plank rows run"),
    ("When do the larch boards arrive?", LONG_EN_2, "content_filter", EN_CUT, "Larch boards arrive"),
    ("كيف تصل ألواح الصرح؟", LONG_AR, "length", AR_CUT, "تصل ألواح الصرح"),
])
def test_a_long_cut_off_reply_says_so_and_ends_not_complete(monkeypatch, user, reply, finish, line, opening):
    text, end, trace = _turn(monkeypatch, user, [text_reply(reply, finish=finish)])
    assert opening in text  # what streamed stays on the screen
    assert line in text
    assert end["complete"] is False
    assert trace["complete"] is False
    assert trace["ended"] == "withheld"
    assert trace["cut_short"] is True


@pytest.mark.parametrize("user,reply", [
    ("How are the plank rows laid out?", LONG_EN_1),
    ("When do the larch boards arrive?", LONG_EN_2),
])
def test_a_long_reply_that_finished_is_the_answer(monkeypatch, user, reply):
    text, end, trace = _turn(monkeypatch, user, [text_reply(reply, finish="stop")])
    assert EN_CUT not in text and AR_CUT not in text
    assert text.strip() == reply
    assert end["complete"] is True
    assert trace["ended"] == "answer"
    assert trace["cut_short"] is False


@pytest.mark.parametrize("user,reply", [
    ("How are the plank rows laid out?", LONG_EN_1),
    ("When do the larch boards arrive?", LONG_EN_2),
])
def test_no_reported_reason_is_not_a_cut(monkeypatch, user, reply):
    # Many providers omit the reason on the last chunk: no reason is not a cut.
    text, end, trace = _turn(monkeypatch, user, [text_reply(reply, finish=None)])
    assert EN_CUT not in text
    assert end["complete"] is True
    assert trace["ended"] == "answer"


@pytest.mark.parametrize("user,stub,finish,line,cut_line", [
    ("What do the plank rows add up to?", "QRZ", "length", EN_INCOMPLETE, EN_CUT),
    ("ما مجموع بنود الألواح؟", "Vexl", "content_filter", AR_INCOMPLETE, AR_CUT),
])
def test_a_short_cut_off_reply_is_withheld_and_not_doubled(monkeypatch, user, stub, finish, line, cut_line):
    # Under SHORT_REPLY_CHARS the reply is withheld whole: the incomplete
    # line stands in, and the cut-short line does NOT stack on top of it.
    text, end, trace = _turn(monkeypatch, user, [text_reply(stub, finish=finish)])
    assert line in text
    assert cut_line not in text
    assert stub not in text
    assert end["complete"] is False
    assert trace["ended"] == "withheld"
    assert trace["cut_short"] is False


@pytest.mark.parametrize("user,reply,line", [
    ("How are the plank rows laid out?", LONG_EN_1, EN_CUT),
    ("كيف تصل ألواح الصرح؟", LONG_AR, AR_CUT),
])
def test_on_the_sheet_a_cut_off_reply_ends_withheld(monkeypatch, user, reply, line):
    text, end, _ = _turn(monkeypatch, user, [text_reply(reply, finish="length")], driver="sheet")
    assert line in text
    assert end["complete"] is False
    assert end["ended"] == "withheld"


@pytest.mark.parametrize("user,reply,line", [
    ("How are the plank rows laid out?", LONG_EN_1, EN_CUT),
    ("When do the larch boards arrive?", LONG_EN_2, EN_CUT),
])
def test_a_cut_off_closing_at_the_ceiling_says_so(monkeypatch, user, reply, line):
    # One step allowed: the model spends it on a tool, then the closing call
    # (no tools) is itself cut off. The stop line does not stand in -- words
    # were written -- but the cut-short line is added and the end event is
    # not complete.
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", "1")
    text, end, _ = _turn(monkeypatch, user, [tool_reply("list_memory", {}),
                                             text_reply(reply, finish="length")], driver="sheet")
    assert line in text
    assert end["complete"] is False
    assert end["ended"] == "ceiling"
