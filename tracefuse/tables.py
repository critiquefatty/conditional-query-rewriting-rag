"""Regenerate the manuscript's main retrieval table."""

import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with gzip.open(ROOT / "turn_ranks.csv.gz", "rt", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))

methods = {
    "raw": "BM25, current question",
    "sparse_self": "BM25, retrieval feedback", "sparse_answer": "BM25, answer feedback",
    "hybrid_self": "TraceFuse, retrieval feedback",
    "hybrid_answer": "TraceFuse, answer feedback",
}
test = [row for row in rows if row["split"] == "test"]


def metrics(records, method):
    ranks = [int(row[method]) for row in records]
    n = len(ranks)
    return [100 * sum(r > 0 for r in ranks) / n, 100 * ranks.count(1) / n,
            100 * sum(1 / r for r in ranks if r > 0) / n]


def output(name, lines):
    (ROOT / name).write_text("\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")

lines = []
for method, label in methods.items():
    hit, first, mrr = metrics(test, method)
    lines.append(rf"{label} & {hit:.2f} & {first:.2f} & {mrr:.2f} \\")
for filename, label in (
    ("disco-test.json", "DiSCo"),
    ("chatretriever-test.json", "ChatRetriever"),
    ("dragon-multiturn-test.json", "DRAGON-Multiturn"),
):
    result_path = ROOT / filename
    if not result_path.exists():
        continue
    result = json.loads(result_path.read_text(encoding="utf-8"))
    records = result["rows"]
    if len(records) != len(test) or len({tuple(row["key"]) for row in records}) != len(test):
        raise ValueError(f"Unexpected test population in {filename}")
    rank_records = [{"baseline": row["rank"] or 0} for row in records]
    hit, first, mrr = metrics(rank_records, "baseline")
    lines.append(rf"{label} & {hit:.2f} & {first:.2f} & {mrr:.2f} \\")
output("retrieval_rows.tex", lines)
