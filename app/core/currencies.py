"""The one table of currencies: what a figure can be written in.

Every reader of money takes its codes and symbols from here. A currency is
never worked out from a word: "riyal" or "dirham" with no country named stays
that word.

A code is matched in capitals only, also inside a case-insensitive pattern:
in lower case many ISO 4217 codes are ordinary words ("all", "top", "try").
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

#: Regex fragments (no capture groups).
CODE_PATTERN = "(?-i:" + "|".join(sorted(CODES)) + ")"
SYMBOL_PATTERN = "(?:" + "|".join(re.escape(s) for s in SYMBOLS) + ")"
CODE_OR_SYMBOL_PATTERN = f"(?:{CODE_PATTERN}|{SYMBOL_PATTERN})"
