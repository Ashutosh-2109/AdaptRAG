"""Adaptive and fixed retrieval over HotpotQA distractor passages."""
import json
import math
import re
import time
import urllib.request
from collections import Counter
from operator import add, sub, mul

STOP = set("a an the of in on to by is was were are and or for what which who where when how did does do has had have that this with as from at both same s".split())


def terms(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP]


def direct(q):
    match = re.fullmatch(r"(?:what is\s+)?(-?\d{1,12})\s*([+*-])\s*(-?\d{1,12})\s*\??", q.strip(), re.I)
    if match:
        x, op, y = match.groups()
        return str({"+": add, "-": sub, "*": mul}[op](int(x), int(y)))
    match = re.fullmatch(r"(uppercase|lowercase|reverse)\s+(.+)", q.strip(), re.I)
    if match:
        op, value = match.groups()
        return {"uppercase": value.upper(), "lowercase": value.lower(), "reverse": value[::-1]}[op.lower()]
    return None


def classify(q):
    if direct(q) is not None:
        return "simple"
    if len(q.split()) >= 13 or re.search(r"\b(both|same|or|earlier|later|whose|than|and|before|after)\b", q, re.I):
        return "complex"
    return "knowledge-dependent"
