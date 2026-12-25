"""The certificate worked on either basis of the earlier certificates and with the
advance recovered; the clearance under a stopped fall; a refused bill names the
bills that can be read."""
import pytest

from app.agents.hats.commercial.formulas.construction_formulas_additions import interim_payment_to_date
from app.agents.hats.safety.formulas.construction_formulas_safety import fall_clearance
from app.core import bill_aggregate

IPC = dict(work_value_to_date=900_000, retention_percent=5)


@pytest.mark.parametrize("before, retained, recovered, net, due", [
    ("500,000.00", "25,000.00", "100,000.00", 375_000, 300_000),    # this period's 400,000 less 25%
    ("700,000.00", "35,000.00", "140,000.00", 525_000, 150_000),    # this period's 200,000 less 25%
])
def test_earlier_work_before_deductions_carries_the_same_deductions(before, retained, recovered, net, due):
    r = interim_payment_to_date(**IPC, previous_work_value=float(before.replace(",", "")), advance_recovery_percent=20)
    assert r["previously_certified_net"] == net and r["advance_recovery_to_date"] == 180_000
    assert r["amount_due"] == due
    assert (f"Earlier certificates, net = work {before} - retention {retained} - advance recovery {recovered} "
            f"= {net:,.2f}") in r["working"]
    assert "Advance recovery = 20% x work done 900,000.00 = 180,000.00" in r["working"]
    assert "advance_recovery_not_given" not in r


@pytest.mark.parametrize("work, net, due", [(500_000, 375_000, 300_000), (800_000, 600_000, 75_000)])
def test_the_two_bases_give_one_answer(work, net, due):
    by_work = interim_payment_to_date(**IPC, previous_work_value=work, advance_recovery_percent=20)
    by_net = interim_payment_to_date(**IPC, previously_certified=net, advance_recovery_percent=20)
    assert by_work["amount_due"] == by_net["amount_due"] == due


@pytest.mark.parametrize("advance, retained, before", [(150_000, 42_000, 610_000), (100_000, 30_000, 670_000)])
def test_the_advance_is_recovered_up_to_the_advance_and_the_limits_hold_before_too(advance, retained, before):
    r = interim_payment_to_date(**IPC, previous_work_value=800_000, advance_recovery_percent=20,
                                advance_recovery_limit=advance, retention_limit=retained)
    assert r["advance_recovery_to_date"] == advance and r["retention_to_date"] == retained
    assert r["previously_certified_net"] == before      # the limits held on the earlier work too
    assert any(w.endswith(f"held at the advance {advance:,.2f}") for w in r["working"])


def test_no_recovery_given_is_said_and_takes_nothing():
    r = interim_payment_to_date(**IPC, previously_certified=0)
    assert r["advance_recovery_to_date"] == 0 and r["amount_due"] == 855_000
    assert "advance_recovery_percent" in r["advance_recovery_not_given"]


@pytest.mark.parametrize("extra, said", [
    (dict(previously_certified=1, previous_work_value=1), "not both"),
    ({}, "neither has a default"),
    (dict(previously_certified=0, advance_recovery_percent=101), "between 0 and 100"),
    (dict(previously_certified=0, advance_recovery_percent=-1), "between 0 and 100"),
    (dict(previously_certified=0, advance_recovery_percent=5, advance_recovery_limit=-1), "must be >= 0"),
    (dict(previously_certified=0, advance_recovery_limit=5), "without advance_recovery_percent"),
    (dict(previous_work_value=-1), "must be >= 0"),
])
def test_a_certificate_that_cannot_be_worked_says_why(extra, said):
    assert said in interim_payment_to_date(**IPC, **extra)["error"]


@pytest.mark.parametrize("percent", [0, 100])
def test_the_ends_of_the_recovery_range_are_taken(percent):
    r = interim_payment_to_date(**IPC, previously_certified=0, advance_recovery_percent=percent,
                                advance_recovery_limit=0 if not percent else None)
    assert r["advance_recovery_to_date"] == 900_000 * percent / 100


FALL = dict(lanyard_length_m=1.5, deceleration_distance_m=1.0, harness_ring_height_above_feet_m=1.5)


@pytest.mark.parametrize("anchor, left, reaches", [(8, 4, False), (3, -1, True)])
def test_clearance_is_measured_down_from_the_anchor(anchor, left, reaches):
    r = fall_clearance(anchor_height_above_lower_level_m=anchor, **FALL)
    assert (r["distance_needed_below_anchor_m"], r["clearance_left_m"], r["reaches_lower_level"]) == (4.0, left, reaches)
    assert r["working"] == [
        "Feet below the anchor when stopped = lanyard 1.5 + deceleration 1 + ring above feet 1.5 = 4 m",
        f"Clearance left = anchor {anchor} m above the level below - 4 m = {left} m",
        "Not given, left out: harness stretch, safety margin."]


@pytest.mark.parametrize("anchor, left", [(4.5, -0.4), (5.5, 0.6)])
def test_stretch_and_margin_count_and_a_margin_alone_is_not_contact(anchor, left):
    r = fall_clearance(anchor_height_above_lower_level_m=anchor, harness_stretch_m=0.3, safety_margin_m=0.6, **FALL)
    assert r["distance_needed_below_anchor_m"] == 4.9 and r["clearance_left_m"] == left
    assert r["reaches_lower_level"] is False                # 4.3 m to the feet
    assert r["working"] == [
        "Feet below the anchor when stopped = lanyard 1.5 + deceleration 1 + harness stretch 0.3 + ring above feet 1.5 = 4.3 m",
        f"Clearance left = anchor {anchor} m above the level below - 4.3 m - safety margin 0.6 m = {left} m"]


def test_feet_at_the_level_below_is_contact():
    assert fall_clearance(anchor_height_above_lower_level_m=4, **FALL)["reaches_lower_level"] is True


@pytest.mark.parametrize("name", ["anchor_height_above_lower_level_m", *FALL, "harness_stretch_m", "safety_margin_m"])
def test_a_negative_distance_is_refused_by_name(name):
    kw = {"anchor_height_above_lower_level_m": 8, **FALL, name: -0.1}
    assert fall_clearance(**kw) == {"error": f"{name} must be >= 0."}


def _refuse(monkeypatch, readable):
    printed = {"id": "p1", "original_name": "Priced bill.pdf", "doc_type": "boq"}
    monkeypatch.setattr(bill_aggregate.document_ref, "locate", lambda project, ref: (printed, "proj", "own"))
    monkeypatch.setattr(bill_aggregate, "derived_bill_documents",
                        lambda project, document_id=None: [] if document_id else readable)
    return bill_aggregate.read_project_bill("proj", document_id="p1", text="pump")


def test_a_printed_bill_with_no_copy_of_its_own_names_the_copies_there_are(monkeypatch):
    r = _refuse(monkeypatch, [{"id": f"b{n}", "original_name": f"bill {n}.xlsx"} for n in range(12)])
    assert r["reason"] == bill_aggregate.NO_DERIVED_SHEET and r["bills_total"] == 12
    assert r["bills"][0] == {"document_id": "b0", "filename": "bill 0.xlsx"} and len(r["bills"]) == 10
    assert "listed in bills" in r["message"]


def test_with_no_copy_in_the_project_none_is_named(monkeypatch):
    r = _refuse(monkeypatch, [])
    assert "bills" not in r and "listed in bills" not in r["message"]
