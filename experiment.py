"""Compare adaptive and fixed retrieval on the same HotpotQA questions."""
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
    """Lowercase, delete ASCII punctuation, drop English articles and split.

    >>> normalize("The Eiffel Tower!")
    ['eiffel', 'tower']
    """
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def score(pred, gold):
    """Return (exact match, token F1) for a prediction and reference answer.

    Abstentions score zero. Yes, no and noanswer require exact agreement.
    Counter intersection limits each shared token to its smaller count.

    >>> score("New York", "New York City")
    (0, 0.8)
    >>> score(None, "Paris")
    (0, 0)
    """
    if pred is None:
        return 0, 0
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return 1, 1
    if any(" ".join(x) in {"yes", "no", "noanswer"} for x in (a, b)):
        return 0, 0
    return 0, 2*sum((Counter(a) & Counter(b)).values())/(len(a)+len(b))


def dataset(path):
    """Yield question dictionaries from a Hugging Face rows response or JSONL.

    The .json branch loads the complete rows array. The JSONL branch
    parses one record at a time before main groups the examples.
    """
    if path.suffix == ".json":
        for item in json.loads(path.read_text(encoding="utf8"))["rows"]:
            yield item["row"]
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def summarize(rows):
    """Aggregate a nonempty list of scored results for one pipeline.

    Means include abstentions. The retrieved flag measures how often a
    question triggered any search. Attempts counts every search per question.
    Failures count final abstentions by reason. Attempt failures also include
    intermediate rejections that later led to a successful answer.
    """
    result = {"n": len(rows)}
    for key in ("em", "f1", "retrieved", "attempts", "abstained", "latency_ms", "input_tokens", "output_tokens", "tokens"):
        result[key] = round(mean(r[key] for r in rows), 5)
    result["wrong_answers"] = sum(not r["abstained"] and not r["em"] for r in rows)
    result["failures"] = dict(Counter(r["reason"] for r in rows if r["abstained"]))
    result["attempt_failures"] = dict(Counter(e["failure"] for r in rows for e in r["trace"] if "failure" in e))
    return result


def main():
    """Run both pipelines and save config.json, traces.jsonl and summary.json.

    Choose a fresh output directory. Each question uses its own distractor
    passages. The reference answer is used only after inference for scoring
    and logging. Tracking mode controls W&B independently of local files.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/Adaptive_RAG_HotpotQA_Dataset/questions/test.jsonl"))
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--threshold", type=float, default=.6)
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--mode", choices=["offline", "online", "disabled"], default="offline")
    p.add_argument("--out", type=Path, default=Path("runs/pilot"))
    args = p.parse_args()
    if not 1 <= args.attempts <= 5 or not 0 <= args.threshold <= 1 or args.limit < 1:
        p.error("Use 1–5 attempts, threshold in [0,1] and a positive limit")
    # Shuffle within each type and difficulty, then draw one per group per round.
    pools = {}
    for item in dataset(args.data):
        pools.setdefault((item["type"], item["level"]), []).append(item)
    rng = random.Random(42)
    for pool in pools.values():
        rng.shuffle(pool)
    examples = []
    while any(pools.values()) and len(examples) < args.limit:
        examples.extend(pool.pop() for pool in pools.values() if pool)
    examples = examples[:args.limit]
    if not examples:
        p.error("Empty dataset")
    args.out.mkdir(parents=True, exist_ok=False)
    import wandb
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out/"config.json").write_text(json.dumps(config, indent=2))
    # Warm up the model before solve starts measuring latency.
    generate("Reply OK", args.model)
    with wandb.init(project="adapt-rag", mode=args.mode, config=config, name=args.out.name) as run:
        groups = {"adaptive": [], "fixed": []}
        table = wandb.Table(columns=["id", "pipeline", "question", "gold", "prediction", "reason", "f1", "trace"])
        with (args.out/"traces.jsonl").open("w", encoding="utf8") as log:
            for j, example in enumerate(examples):
                q, c = example["question"], example["context"]
                docs = [(t, " ".join(s)) for t, s in zip(c["title"], c["sentences"], strict=True)]
                metrics = {}
                # Alternate which pipeline runs first to reduce order effects.
                for name in (list(groups) if j % 2 == 0 else list(groups)[::-1]):
                    row = solve(q, docs, name == "adaptive", args.attempts, args.threshold, args.model)
                    row["em"], row["f1"] = score(row["prediction"], example["answer"])
                    row.update(pipeline=name, id=example["id"], question=q, gold=example["answer"])
                    groups[name].append(row)
                    print(json.dumps(row), file=log, flush=True)
                    print(j+1, name, row["reason"], row["tokens"], row["latency_ms"], flush=True)
                    table.add_data(row["id"], name, q, row["gold"], row["prediction"] or "ABSTAIN",
                                   row["reason"], row["f1"], json.dumps(row["trace"]))
                    metrics.update({f"{name}/{k}": v for k, v in row.items() if isinstance(v, (float, int))})
                    metrics[f"{name}/incorrect"] = 1-row["em"]
                # Record the pair at one W&B step so both curves refer to the same question.
                run.log(metrics)
        summary = {name: summarize(rows) for name, rows in groups.items()}
        (args.out/"summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        run.log({"execution_traces": table})
        for name, values in summary.items():
            for key, value in values.items():
                run.summary[f"{name}/summary/{key}"] = value


if __name__ == "__main__":
    main()
