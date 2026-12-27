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


def rank(query, docs):
    """BM25 with doubled titles."""
    bags = [Counter(terms(f"{t} {t} {p}")) for t, p in docs]
    avg = sum(map(Counter.total, bags)) / max(len(bags), 1) or 1
    df = Counter(w for b in bags for w in b)
    weights = {w: math.log((len(bags)+1)/(df[w]+0.5)) for w in terms(query)}
    scores = []
    for i, b in enumerate(bags):
        k = 1.2 * (0.25 + 0.75*b.total()/avg)
        score = sum(weight * 2.2*b[w]/(b[w]+k) for w, weight in weights.items())
        if score > 0:
            scores.append((score, i))
    return sorted(scores, reverse=True)


def generate(prompt, model):
    payload = dict(model=model, prompt=prompt, stream=False,
                   options=dict(temperature=0, seed=42, num_predict=40, num_ctx=4096))
    with urllib.request.urlopen("http://localhost:11434/api/generate", json.dumps(payload).encode(), timeout=300) as r:
        data = json.load(r)
    return data["response"].strip(), data["prompt_eval_count"], data["eval_count"]
