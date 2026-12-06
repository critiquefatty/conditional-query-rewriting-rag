"""Recompute paired retrieval and answer scores from the packaged TraceFuse archives."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from metrics_core import answer_metrics

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "core" / "causal_fuse"
PROBES = CORE / "probes"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATASET_SHA256 = "f0c034c249663d7b3cb08b19cf2cc2c3d101372485be982621d4711931a1ce00"


def indexed(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    index = {tuple(row["key"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate key in {path}")
    return index


def reference_answers():
    dataset = DATA / "multidoc2dial.zip"
    if hashlib.sha256(dataset.read_bytes()).hexdigest().lower() != DATASET_SHA256:
        raise ValueError("Unexpected MultiDoc2Dial release")
    references = {}
    with ZipFile(dataset) as archive:
        for split in ("train", "validation"):
            path = f"multidoc2dial/multidoc2dial_dial_{split}.json"
            groups = json.loads(archive.read(path))["dial_data"]
            for domain, dialogues in groups.items():
                for dialogue in dialogues:
                    turns = dialogue["turns"]
                    for index, turn in enumerate(turns):
                        if turn["role"] != "user":
                            continue
                        next_turn = turns[index + 1:index + 2]
                        reply = next_turn[0]["utterance"] if next_turn and next_turn[0]["role"] == "agent" else None
                        key = (domain, dialogue["dial_id"], turn["turn_id"])
                        if key in references:
                            raise ValueError(f"Duplicate dataset key {key}")
                        references[key] = (turn["utterance"], reply)
    return references


def retrieval(ranking, gold):
    ranks = {pid: rank for rank, pid in enumerate(ranking, 1)}
    first = min((ranks[pid] for pid in gold if pid in ranks), default=0)
    metrics = {f"Hit@{k}": float(0 < first <= k) for k in (1, 3, 5)}
    metrics["MRR@5"] = 1 / first if 0 < first <= 5 else 0.0
    if len(ranking) >= 12:
        metrics["Hit@12"] = float(0 < first <= 12)
        metrics["Recall@12"] = sum(0 < ranks.get(pid, 0) <= 12 for pid in gold) / len(gold)
    return metrics


def emit(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def interval(values, left, right):
    by_dialogue = defaultdict(lambda: np.zeros(2))
    for key, methods in values:
        by_dialogue[key[:2]] += (1, methods[right] - methods[left])
    cluster = np.stack([by_dialogue[key] for key in sorted(by_dialogue)])
    rng = np.random.default_rng(3565)
    counts = rng.multinomial(len(cluster), np.full(len(cluster), 1 / len(cluster)), size=10_000)
    totals = counts @ cluster
    return np.quantile(totals[:, 1] / totals[:, 0], [0.025, 0.975]) * 100


def main():
    references = reference_answers()
    old_e = indexed(DATA / "E_answer_reference_original.jsonl")
    selected_references = []
    scores = defaultdict(list)
    paired_rows = []
    for split in ("dev", "E"):
        ranks = indexed(CORE / f"{split}_ranks.jsonl")
        blind = indexed(PROBES / f"blind_{split}.jsonl")
        loo = indexed(PROBES / f"loo_{split}.jsonl")
        assert ranks.keys() == blind.keys() == loo.keys()
        if split == "E":
            assert ranks.keys() == old_e.keys()
        for key, row in ranks.items():
            question, reference = references[key]
            assert question == row["question"]
            if split == "E":
                assert reference == old_e[key]["reference"] and row["gold"] == old_e[key]["pids"]
            assert blind[key]["pool"] == row["hist"] and blind[key]["turn"] == loo[key]["turn"]
            turn = blind[key]["turn"]
            selected_references.append(dict(split=split, key=key, reference=reference))
            views = ["All"] + (["Turn2+"] if turn >= 2 else []) + (["Turn4+"] if turn >= 4 else [])
            if turn >= 2 and row["stratum"] in ("Same", "Switch"):
                views.append(row["stratum"])
            metrics = {}
            if row["gold"]:
                for name, ranking in (("BM25_raw", row["bm25"]), ("BGE_raw", row["bge"]),
                                      ("Dual_rank_feedback", blind[key]["pool"]), ("Dual_LOO", loo[key]["pool"])):
                    for metric, value in retrieval(ranking, set(row["gold"])).items():
                        metrics.setdefault(metric, {})[name] = value
            if isinstance(reference, str) and reference.strip():
                for name, arm in (("Dual_rank_feedback", blind), ("Dual_LOO", loo)):
                    qa = answer_metrics(arm[key]["answer"], reference)
                    for metric in ("Token_F1", "ROUGE-L", "Exact_Match", "Literal_Insufficiency"):
                        if row["gold"]:
                            metrics.setdefault(metric, {})[name] = qa[metric]
                        metrics.setdefault(f"{metric}_all_answer_refs", {})[name] = qa[metric]
            for metric, methods in metrics.items():
                for view in views:
                    scores[split, view, metric].append((key, methods))
            paired_rows.append(dict(split=split, domain=key[0], dialogue=key[1], turn_id=key[2],
                                    user_turn=turn, stratum=row["stratum"], gold=len(row["gold"]),
                                    updated=int(loo[key]["updated"]),
                                    rank_feedback_F1=metrics.get("Token_F1_all_answer_refs", {}).get("Dual_rank_feedback", ""),
                                    loo_F1=metrics.get("Token_F1_all_answer_refs", {}).get("Dual_LOO", "")))
    RESULTS.mkdir(exist_ok=True)
    output = []
    for (split, group, metric), values in scores.items():
        base, experiment = "Dual_rank_feedback", "Dual_LOO"
        methods = values[0][1]
        assert all(item.keys() == methods.keys() for _, item in values)
        means = {name: 100 * sum(item[name] for _, item in values) / len(values) for name in methods}
        low, high = interval(values, base, experiment)
        output.append(dict(split=split, group=group, metric=metric, n=len(values),
                           dialogues=len({key[:2] for key, _ in values}),
                           bm25_raw=means.get("BM25_raw", ""), bge_raw=means.get("BGE_raw", ""),
                           dual_rank_feedback=means[base], dual_loo=means[experiment],
                           delta_pp=means[experiment] - means[base], ci_low=low, ci_high=high))
    with (DATA / "probe_answer_references.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected_references:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    emit(RESULTS / "paired_metrics.tsv", output)
    emit(RESULTS / "paired_turns.tsv", paired_rows)
    print(f"Scored {len(paired_rows)} archived paired turns; wrote {len(output)} metric rows.")


if __name__ == "__main__":
    main()
