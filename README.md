# AdaptRAG v1.0.0

[Version 1 project walkthrough in Hinglish](PROJECT_V1.md) · [Version 1 source](https://github.com/Ashutosh-2109/AdaptRAG/tree/v1.0.0)

[Read the code guide in Hinglish](CODE_GUIDE.md) for a step-by-step example of regex tokenization, Python set membership and a reading order for all six modules.

A paired comparison of adaptive and fixed retrieval with local Qwen 2.5 7B, BM25 and W&B. The [curated HotpotQA archive](https://drive.google.com/drive/folders/1BwgBttRDT_7VA8I73tps3yOUkcR2Rjp6?usp=sharing) derives from [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa). Each question uses its own distractor passages. No answer, supporting fact, gold document ID or category label enters the reader or retriever.

## Pilot findings

| Per question unless indicated | Adaptive | Fixed |
|---|---:|---:|
| Exact matches | 7/12 | 6/12 |
| Mean answer F1 | 58.3% | 50.0% |
| Retrieved at least once | 100% | 100% |
| Mean searches | 2.17 | 1.00 |
| Mean wall time | 4.93 s | 2.30 s |
| Mean input + output tokens | 1,028 | 565 |
| Abstentions | 4 | 5 |
| Incorrect nonempty answers | 1 | 1 |

Adaptive retrieval cost more on this sample. It recovered one extra answer (Democritus) on the first attempt with a smaller context. Retries produced no additional exact matches over fixed retrieval. Both systems returned Neil for a question whose reference was Macklemore. A matching span alone cannot establish correctness.

These are 12 paired observations from the 150-question test split, two per combination of bridge/comparison and easy/medium/hard, sampled with seed 42. All 12 routed to complex. This pilot cannot establish statistical equivalence or estimate savings on traffic with simple queries. Latency includes routing, ranking and local inference after warm-up, excludes data loading and logging, and can vary with caching and hardware. The first pipeline alternates by question. Tokens sum Ollama prompt and generation counts across calls, including retries. EM and bag-of-words token F1 normalize case, ASCII punctuation, English articles and whitespace. Abstentions score zero.

[W&B screenshot](results/wandb.png) · [Local report](results/report.html) · [Paired traces](results/traces.jsonl) · [Aggregates](results/summary.json)

## Run locally

Use Python 3.11+ and Ollama serving localhost on port 11434. From an activated environment in PowerShell, run the following. The data and model downloads are only needed on first setup.

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python -m gdown "https://drive.google.com/drive/folders/1BwgBttRDT_7VA8I73tps3yOUkcR2Rjp6" -O data
Expand-Archive data/Adaptive_RAG_HotpotQA_Dataset.zip data
python -m unittest -v
python ask.py "What is 9 * 12?"
python ask.py "Who wrote Gathering Blue?" --docs data/Adaptive_RAG_HotpotQA_Dataset/corpus/documents.jsonl
python experiment.py --limit 12 --out runs/paired
python experiment.py --limit 150 --out runs/full
```

Choose a fresh output directory each time. Use `--data` for a curated validation JSONL or a Hugging Face distractor rows API JSON response. For a private corpus, pass a UTF-8 text file with blank lines between passages to ask.py. Missing evidence leads to abstention.

## Decision rules

* Simple requests use deterministic arithmetic or text transforms and skip retrieval. Other questions with comparison cues or at least 13 words route to complex. Remaining factual questions route to knowledge-dependent.
* Adaptive BM25 adds up to two new passages for complex queries or one for knowledge-dependent queries per attempt. Confidence is the fraction of unique non-stopword query terms in the accumulated context, halved for complex questions with only one passage. This is a heuristic, not a calibrated probability.
* Below `--threshold 0.6`, generation is skipped. Low confidence, UNKNOWN or an unsupported span triggers expansion with capitalized terms from retrieved passages. The system stops after `--attempts 3` by default or when no new evidence is available.
* Fixed BM25 always searches once for up to four passages. Both readers use the same prompt and temperature zero. They accept short spans found in context or yes/no. Yes/no relies on the model's judgment. Long passages are clipped at 1,100 characters.

## Tracking

The default W&B mode is offline. Use `--mode online` after W&B login for hosted tracking. Windows Application Control blocked the native W&B service during setup here. The pilot used `--mode disabled --out runs/balanced` followed by replay with the W&B 0.17.9 Python backend in an isolated environment. Offline run `kj5gt7iw` recorded 24 traces, per-question metrics, failure counts and aggregates. The screenshot shows the exported W&B console summary and execution table rendered locally by report.py.

To publish the included results to your own W&B account without running the model again, use the following in an environment with the standard SDK available. This sends the questions, references, predictions and traces to W&B.

```powershell
wandb login
python replay.py results --mode online
```
