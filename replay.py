"""Log a completed paired experiment without rerunning inference."""
import argparse
import json
from pathlib import Path


def replay(folder, mode):
    import wandb
    config = json.loads((folder/"config.json").read_text())
    rows = [json.loads(line) for line in (folder/"traces.jsonl").read_text(encoding="utf8").splitlines()]
    summary = json.loads((folder/"summary.json").read_text())
    assert len(rows) == sum(group["n"] for group in summary.values())
    settings = {}
    if wandb.__version__ == "0.17.9":
        settings["settings"] = wandb.Settings(_disable_service=True, start_method="thread")
    with wandb.init(project="adapt-rag", name=folder.name+"-replay", mode=mode,
                    config=dict(config, replay=True), **settings) as run:
        table = wandb.Table(columns=["id", "pipeline", "question", "gold", "prediction", "category", "reason", "trace"])
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a["id"] == b["id"] and a["pipeline"] != b["pipeline"]
            metrics = {}
            for row in (a, b):
                name = row["pipeline"]
                table.add_data(row["id"], name, row["question"], row["gold"], row["prediction"] or "ABSTAIN",
                               row["category"], row["reason"], json.dumps(row["trace"]))
                metrics.update({f"{name}/{k}": v for k, v in row.items() if isinstance(v, (int, float))})
            run.log(metrics)
        run.log({"execution_traces": table})
        for name, values in summary.items():
            for key, value in values.items():
                if isinstance(value, dict):
                    for reason, count in value.items():
                        run.summary[f"{name}/{key}/{reason}"] = count
                else:
                    run.summary[f"{name}/mean_or_count/{key}"] = value
        print("W&B run", run.id, "logged", len(rows), "traces", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=["online", "offline"], default="offline")
    args = parser.parse_args()
    replay(args.folder, args.mode)
