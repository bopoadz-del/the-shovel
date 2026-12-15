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
