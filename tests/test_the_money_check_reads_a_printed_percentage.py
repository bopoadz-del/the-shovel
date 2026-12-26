"""A percentage printed in the contract, of an amount printed in the contract, is
a figure the money check lets through; one nobody printed is still refused.

The check read "0.1%" in an excerpt as the number 0.1, so 0.1% of the contract
amount matched nothing and the right answer was replaced by "I don't have a
rate on file", though the platform's own rule tells the model it may state it.
Every contract and figure here is invented.
"""
import pytest

from app.agents import runtime as rt

AMOUNT = 62_480_000.00
CONTRACT = (
    f"[doc_id=c1 chunk=1 score=0.900] Accepted Contract Amount: SAR {AMOUNT:,.2f} excluding VAT.\n\n"
    "[doc_id=c1 chunk=2 score=0.880] Delay damages for the whole of the Works: 0.1% of the Accepted Contract Amount "
    "per calendar day. For a Milestone: 0.015% per calendar day.\n\n"
    "[doc_id=c1 chunk=3 score=0.870] Advance payment 10%. Retention 5 per cent. Performance Security 7.5%."
)


def _answer(ask, answer, context=CONTRACT):
    return rt.gate_cost_answer(answer, rag_context=context, user_message=ask)


@pytest.mark.parametrize("ask,answer", [
    ("Calculate the delay damages per calendar day in SAR for the whole of the Works",
     "0.1% of the Accepted Contract Amount is SAR 62,480.00 per calendar day."),
    ("What are the delay damages per calendar day for a Milestone in SAR?",
     "0.015% of the amount is SAR 9,372.00 per calendar day."),
    ("Milestones 3 and 4 are each 20 days late, what are the combined damages in SAR?",
     "Two Milestones for 20 days each come to SAR 374,880.00."),
    ("The Works are 30 days late, how much is that in SAR?", "That is SAR 1,874,400.00."),
    ("Calculate the Advance Payment in SAR", "10% is SAR 6,248,000.00."),
    ("Calculate the Retention Money in SAR", "5% is SAR 3,124,000.00."),
    ("Calculate the Performance Security in SAR", "7.5% is SAR 4,686,000.00."),
])
def test_a_printed_percentage_of_a_printed_amount_stays(ask, answer):
    assert _answer(ask, answer) == answer


@pytest.mark.parametrize("ask,answer", [
    ("Calculate the delay damages per calendar day in SAR", "That is SAR 7,344.00 per calendar day."),
    ("Calculate the Retention Money in SAR", "The retention is SAR 5,100,000.00."),
    # 13% is printed nowhere; it is 130 times the 0.1%, and nobody spoke of 130 days
    ("What is the mobilisation sum in SAR?", "13% is SAR 8,122,400.00."),
    ("The Works are 30 days late, how much is that in SAR?", "For 31 days that is SAR 1,936,880.00."),
    ("The Works are 30 days late, how much is that in SAR?", "That is SAR 1,875,000.00."),  # near, not it
])
def test_a_figure_no_printed_percentage_gives_is_still_refused(ask, answer):
    assert _answer(ask, answer) == rt._CG_REFUSAL


def test_a_percentage_is_read_at_the_digits_printed():
    grounded = rt._cg_grounded_numbers(CONTRACT, [])
    assert AMOUNT * 0.00015 in [pytest.approx(v) for v in grounded.percent_products]
    assert not rt._cg_percent_grounds(AMOUNT * 0.0002, grounded)   # 0.015 is not 0.02


@pytest.mark.parametrize("share,amount,times,holds", [
    ("0.0137", 84_123_456.78, 20, True),     # the daily amount written to the cent, twenty times
    ("0.0137", 84_123_456.78, 365, True),
    ("1", 250.0, 20, False),                 # 2.50: some whole number of them is near any figure
])
def test_a_whole_number_of_a_small_amount_grounds_nothing(share, amount, times, holds):
    grounded = rt._cg_grounded_numbers(f"[doc_id=c2 chunk=1] {share}% a day. The price is SAR {amount:,.2f}.",
                                       [{"role": "user", "content": f"It is {times} days late."}])
    daily = round(amount * float(share) / 100, 2)
    assert rt._cg_percent_grounds(daily, grounded)
    assert rt._cg_percent_grounds(round(daily * times, 2), grounded) is holds


@pytest.mark.parametrize("text,products", [
    ("10% of bay 4200 is cast.", ()),                      # a bare number is no amount
    ("10% of SAR 4,200.00 is retained.", (420.0,)),
    ("VAT 15%. " + " ".join(f"SAR {n}.50" for n in range(1000, 1001 + rt._CG_PERCENT_PRODUCTS_MAX)), ()),   # a long bill
])
def test_only_amounts_count_and_a_long_bill_counts_for_nothing(text, products):
    grounded = rt._cg_grounded_numbers(f"[doc_id=c3 chunk=1] {text}", [])
    assert grounded.percent_products == pytest.approx(products)
