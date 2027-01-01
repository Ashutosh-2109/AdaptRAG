"""Render a local view of a replayed W&B run.

Run python report.py <offline-run-directory> from the project root.
Supply the matching results/wandb-output.txt and results/summary.json.
The script reads the replay table and replaces results/report.html.
"""
import json
import sys
from html import escape
from pathlib import Path

folder = Path(sys.argv[1])
run_id = folder.name.split("-")[-1]
out = Path("results")
log = (out/"wandb-output.txt").read_text(encoding="utf-8-sig")
table = next((folder/"files/media/table").glob("execution_traces*.json"))
rows = json.loads(table.read_text(encoding="utf8"))["data"]
assert run_id in log and len(rows) == 2*json.loads((out/"summary.json").read_text())["adaptive"]["n"]
# Replay table columns 0, 1, 4 and 7 hold ID, pipeline, prediction and trace JSON.
lines = "".join(f"<tr><td>{escape(r[0][:7])}</td><td>{escape(r[1])}</td>"
                f"<td>{escape(r[4])}</td><td>{len(json.loads(r[7]))}</td></tr>" for r in rows)
style = """
body{background:#f3f5f8;color:#142337;font:18px Segoe UI;margin:42px}
h1{font-size:38px;margin:0 0 10px}p{margin:0 0 26px;color:#42556a}
main{display:grid;grid-template-columns: 1.3fr 1fr;gap:24px}
section{border-radius:15px;background:white;padding:22px}
section:first-child{background:#142337;color:#f3f5f8}
h2{font-size:20px;margin:0 0 18px}
pre{font:16px/26px Consolas}
table{width:100%;border-collapse:collapse;text-align:left;font-size:15px}
td,th{border-bottom:1px solid #dde5ed;padding:5px}th{color:#396479}
tr:nth-child(even){background:#eff8f6}
"""
(out/"report.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>AdaptRAG | W&amp;B offline logs</title>
<style>{style}</style>
<h1>AdaptRAG &nbsp; / &nbsp; HotpotQA pilot</h1><p>W&amp;B offline run {escape(run_id)} &nbsp; &bull; &nbsp; Qwen 2.5 7B &nbsp; &bull; &nbsp; {len(rows)//2} paired questions &nbsp; &bull; &nbsp; Local view of exported logs</p>
<main><section><h2>W&amp;B console output &nbsp; / &nbsp; Summary and failures</h2><pre>{escape(log)}</pre></section>
<section><h2>Execution traces &nbsp; / &nbsp; W&amp;B table</h2>
<table><tr><th>ID prefix</th><th>Pipeline</th><th>Prediction</th><th>Attempts</th></tr>{lines}</table></section></main>""", encoding="utf8")
