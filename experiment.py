import argparse
import json
import re
import string
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from rag import solve, generate


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def score(pred, gold):
    if pred is None:
        return 0, 0
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return 1, 1
    if any(" ".join(x) in {"yes", "no", "noanswer"} for x in (a, b)):
        return 0, 0
    return 0, 2*sum((Counter(a) & Counter(b)).values())/(len(a)+len(b))


def dataset(path):
    if path.suffix == ".json":
        for item in json.loads(path.read_text(encoding="utf8"))["rows"]:
            yield item["row"]
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def summarize(rows):
    result = {"n": len(rows)}
    for key in ("em", "f1", "retrieved", "attempts", "abstained", "latency_ms", "input_tokens", "output_tokens", "tokens"):
        result[key] = round(mean(r[key] for r in rows), 5)
    result["wrong_answers"] = sum(not r["abstained"] and not r["em"] for r in rows)
    result["failures"] = dict(Counter(r["reason"] for r in rows if r["abstained"]))
    result["attempt_failures"] = dict(Counter(e["failure"] for r in rows for e in r["trace"] if "failure" in e))
    return result
