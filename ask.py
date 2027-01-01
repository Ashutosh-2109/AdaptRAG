"""Ask a single question against a text file or curated document corpus."""
import argparse
import json
from pathlib import Path

from rag import solve


def documents(path):
    """Load a UTF-8 corpus as a list of (title, passage) pairs.

    A .jsonl file needs title and text fields on each nonblank line.
    Plain text uses blank lines as paragraph boundaries. Passing None
    provides an empty corpus, which still permits direct answers.
    """
    if not path:
        return []
    text = path.read_text(encoding="utf8")
    if path.suffix == ".jsonl":
        rows = (json.loads(line) for line in text.splitlines() if line.strip())
        return [(r["title"], r["text"]) for r in rows]
    return [(f"Paragraph {i}", p.strip()) for i, p in enumerate(text.split("\n\n"), 1) if p.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--docs", type=Path)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--model", default="qwen2.5:7b")
    args = parser.parse_args()
    # The CLI requests fixed mode explicitly, while solve expects an adaptive flag.
    print(json.dumps(solve(args.question, documents(args.docs), not args.fixed, model=args.model), indent=2))
