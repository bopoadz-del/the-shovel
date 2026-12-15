"""The one table of currencies: what a figure can be written in.

Every reader of money takes its codes and symbols from here. A currency is
never worked out from a word: "riyal" or "dirham" with no country named stays
that word.

A code is read in any case ("sar 500" and "SAR 500" are both money), except a
code whose lower-case form is an ordinary word or a construction term
(``WORD_CODES``): that one is read in capitals only, so "all 5", "try again",
"cad drawing" and "tmt bars" stay words, not money.
"""
from __future__ import annotations

import re

#: ISO 4217 codes of currencies in use, and ANG and BGN, which documents
#: written before their replacement still carry.
CODES = frozenset("""
AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN BWP BYN BZD
CAD CDF CHF CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD
GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT
LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR
NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP
STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD UYU UZS VED VES VND VUV WST XAF XCD
XCG XOF XPF YER ZAR ZMW ZWG
""".split())

#: Currency signs, longest first so "US$" is read before "$".
SYMBOLS = ("US$", "$", "€", "£", "¥", "﷼", "₹", "₩", "₱", "₦", "₺", "₽", "₫", "฿", "₴", "₪", "₸",
           "₮", "₲", "₵", "₡", "₭", "₼", "₾", "৳")

#: Short forms bills print that are not ISO codes. Read as written.
ABBREVIATIONS = ("SR", "Dhs", "Dh")

#: Codes whose lower-case form is an ordinary English word or a construction
#: term, so in lower case they are that word, not money: "all 5", "try again",
#: "top 10", "cad drawing" (CAD software, not Canadian dollars), "tmt bars"
#: (reinforcement, not Turkmen manat), "rub down", "gel coat", "shp file"
#: (a shapefile). Only their capitalised form is read as a code; every other
#: code is read in any case, so "sar 500" and "jpy 500" are still money. This
#: is data, not a rule: add a code here when its lower-case form is a word that
#: turns up in construction prose. (Intersected with CODES so a typo is inert.)
WORD_CODES = frozenset(
    "ALL TRY TOP CUP MOP COP BOB GEL CAD PEN RUB MAD BAM SOS RON TMT SHP".split()
) & CODES

#: Regex fragments (no capture groups). Every code is read in any case, except a
#: WORD_CODES code, which is read in capitals only -- the scoped ``(?-i:)`` holds
#: even when a reader wraps the pattern in an outer case-insensitive flag.
_PLAIN_CODES = sorted(CODES - WORD_CODES)
_WORD_CODES = sorted(WORD_CODES)
CODE_PATTERN = "(?:(?i:" + "|".join(_PLAIN_CODES) + ")|(?-i:" + "|".join(_WORD_CODES) + "))"
SYMBOL_PATTERN = "(?:" + "|".join(re.escape(s) for s in SYMBOLS) + ")"
CODE_OR_SYMBOL_PATTERN = f"(?:{CODE_PATTERN}|{SYMBOL_PATTERN})"

# ── Reading a money FIGURE (a code or symbol next to a number) ────────────────
# Reading a figure is not the same as reading a bare currency declaration
# ("amounts in CAD"), which stays CODE_PATTERN. A figure reader has two extra
# jobs, so that a three-letter code is not read as money inside a word, nor a
# capitalised ordinary word on an all-caps drawing or bill read as money:
#
#   1. The currency token starts (and the figure ends) at a word boundary, so
#      "gi(ves) 420" is not VES 420. Use BEFORE_BOUNDARY / AFTER_BOUNDARY; they
#      are here so no figure reader can leave them out.
#   2. A plain code or a symbol is money with any number ("SAR 500", "$5"). A
#      WORD_CODE -- a code whose lower-case form is an ordinary word or a
#      construction term -- is money only when the figure says so: the number
#      is MONEY-SHAPED (a thousands separator or a decimal part, "CAD 1,200.00"
#      or "12,000 CAD"), or a PRICE UNIT follows it ("CAD 850/m3"). Bare
#      "TOP 300", "CAD 102", "TMT 16" on a drawing are a word before a
#      measurement, not money. This
#      is the one place that line is drawn; a reader need only choose the
#      direction (code before or after the number).
BEFORE_BOUNDARY = r"(?<![A-Za-z0-9])"
AFTER_BOUNDARY = r"(?![A-Za-z0-9])"
#: A number carrying a thousands separator or a decimal part.
MONEY_SHAPED_NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+\.\d+)"
#: What a price is per: "/m3", "per tonne", "/ day". Read in any case.
PRICE_UNIT = (r"(?i:(?:/|per\s+)\s*(?:day|month|week|year|hour|hr|man-?hour|m3|m²|m2|"
              r"m³|sqm|sq\s?m|kg|tonne|ton|t|lm|l\.?m|no\.?|unit|each|ea))")
#: Currency token for a figure with the code BEFORE the number: a plain code or
#: symbol reads with any number; a WORD_CODE reads only when a money-shaped
#: number, or a number with a price unit, follows (a lookahead — nothing is
#: consumed, so the reader still captures the number itself).
MONEY_CODE_BEFORE_NUMBER = (
    "(?:(?i:" + "|".join(_PLAIN_CODES) + ")"
    "|" + SYMBOL_PATTERN
    + r"|(?-i:" + "|".join(_WORD_CODES) + r")(?=\s*(?:" + MONEY_SHAPED_NUMBER
    + r"|\d+\s*" + PRICE_UNIT + AFTER_BOUNDARY + r")))"
)
#: Currency token for a figure with the code AFTER the number ("300,000 SAR").
#: A word code reads here only after the end of a money-shaped number: three
#: digits behind a comma, or two behind a point, with at most one space.
MONEY_CODE_AFTER_NUMBER = (
    "(?:(?i:" + "|".join(_PLAIN_CODES) + ")|" + SYMBOL_PATTERN
    + r"|(?:(?<=,\d{3})|(?<=,\d{3}\s)|(?<=\.\d{2})|(?<=\.\d{2}\s))"
    + "(?-i:" + "|".join(_WORD_CODES) + "))"
)
