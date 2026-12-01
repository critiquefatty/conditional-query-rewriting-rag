"""Independently verify the saved rankings and compare methods within dialogues."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from multidoc_data import ensure_archive, load_dataset
from multidoc_eval import BM25


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "benchmark"
METHODS = ("current", "concat", "rewrite", "recent2", "selective")


def raw_targets(split):
    with ZipFile(ensure_archive()) as archive:
        raw = json.loads(archive.read("multidoc2dial/multidoc2dial_dial_" + split + ".json"))
    targets = {}
    for domain, dialogues in raw["dial_data"].items():
        for dialogue in dialogues:
            previous_docs = set()
            number = 0
            for user, agent in zip(dialogue["turns"], dialogue["turns"][1:]):
                if user["role"] != "user":
                    continue
                number += 1
                if agent["role"] != "agent" or not agent["references"]:
                    continue
                refs = {(r["doc_id"], str(r["id_sp"])) for r in agent["references"]}
                docs = {doc for doc, _ in refs}
                stratum = "first" if not previous_docs else "continued" if docs & previous_docs else "switched"
                previous_docs = docs
                key = (domain, dialogue["dial_id"], user["turn_id"])
                targets[key] = (number, user["utterance"], agent["utterance"], agent["da"], refs, stratum)
    return targets


def verify(rows, summary, split):
    targets = raw_targets(split)
    passages, _ = load_dataset()
    sources = {p["id"]: (p["domain"], {(p["doc_id"], span) for span in p["span_ids"]}) for p in passages}
    counts = defaultdict(Counter)
    for row in rows:
        key = (row["domain"], row["dialogue_id"], row["turn_id"])
        number, question, answer, act, gold, stratum = targets.pop(key)
        assert (number, question, answer, act, stratum) == (
            row["turn_number"], row["question"], row["reference_answer"], row["dialogue_act"], row["stratum"])
        assert gold == {(g["doc_id"], g["span_id"]) for g in row["gold_refs"]}
        assert set(row["methods"]) == set(METHODS)
        for method, arm in row["methods"].items():
            hits = arm["hits"]
            assert len(set(hits)) == len(hits) <= 5
            assert all(p in sources for p in hits)
            assert all(0 < i < number for i in arm["history_turns"])
            assert isinstance(arm["history_tokens"], int) and arm["history_tokens"] >= 0
            assert isinstance(arm["query"], str) and arm["query"].strip()
            rank = next((n for n, pid in enumerate(hits, 1)
                         if sources[pid][0] == row["domain"] and gold & sources[pid][1]), None)
            assert rank == arm["rank"], (key, method, rank)
            for group in ("all", stratum, row["domain"]):
                acc = counts[(group, method)]
                acc.update({"total": 1, "top1": int(rank == 1), "top5": int(rank is not None),
                            "reciprocal": 1 / rank if rank else 0, "tokens": arm["history_tokens"]})
    assert not targets and len(rows) == summary["all"]["turns"]
    for (group, method), acc in counts.items():
        block = (summary["all"] if group == "all" else
                 summary["by_stratum"].get(group) or summary["by_domain"][group])
        m = block["methods"][method]
        assert (block["turns"], m["hit1_count"], m["hit5_count"]) == (acc["total"], acc["top1"], acc["top5"])
        assert math.isclose(m["hit1"], acc["top1"] / acc["total"], abs_tol=1e-10)
        assert math.isclose(m["hit5"], acc["top5"] / acc["total"], abs_tol=1e-10)
        assert math.isclose(m["mrr5"], acc["reciprocal"] / acc["total"], abs_tol=1e-10)
        assert math.isclose(m["mean_history_tokens"], acc["tokens"] / acc["total"], abs_tol=1e-10)
    # Replay queries against the corpus to catch errors in the order of the saved candidates.
    index = BM25(passages)
    sample = random.Random(20261130).sample(rows, min(32, len(rows)))
    for row in sample:
        for arm in row["methods"].values():
            assert arm["hits"] == [p["id"] for p, _ in index.search(arm["query"])]
    return len(sample) * len(METHODS)


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo = math.floor(position)
    frac = position - lo
    return ordered[lo] * (1 - frac) + ordered[min(lo + 1, len(ordered) - 1)] * frac


def paired(rows, baseline, seed=20261130, replicates=3000):
    # Resample whole dialogues. The within-dialogue ordering and pairing stays intact.
    groups = defaultdict(lambda: [0, 0, 0.0])
    wins = losses = both = 0
    for row in rows:
        a, b = (row["methods"][name]["rank"] for name in ("selective", baseline))
        won, lost = bool(a) and not b, bool(b) and not a
        wins += bool(won)
        losses += bool(lost)
        both += bool(a and b)
        g = groups[(row["domain"], row["dialogue_id"])]
        g[0] += 1
        g[1] += int(bool(a)) - int(bool(b))
        g[2] += (1 / a if a else 0) - (1 / b if b else 0)
    triplets = list(groups.values())
    rng = random.Random(seed)
    deltas_hit, deltas_mrr = [], []
    for _ in range(replicates):
        # The statistics weight turns, even though the unit of resampling is a dialogue.
        draw = rng.choices(triplets, k=len(triplets))
        n, hits, rr = map(sum, zip(*draw))
        deltas_hit.append(hits / n)
        deltas_mrr.append(rr / n)
    return {"baseline": baseline, "turns": len(rows), "both": both, "only_selective": wins,
            "only_baseline": losses, "neither": len(rows) - both - wins - losses,
            "hit5_difference": (wins - losses) / len(rows),
            "hit5_ci95": [percentile(deltas_hit, q) for q in (.025, .975)],
            "mrr5_difference": sum(g[2] for g in triplets) / len(rows),
            "mrr5_ci95": [percentile(deltas_mrr, q) for q in (.025, .975)]}


def analyze(split):
    rows = [json.loads(line) for line in (OUTPUT / f"{split}_turns.jsonl").read_text().splitlines()]
    summary = json.loads((OUTPUT / f"{split}_summary.json").read_text())
    replayed = verify(rows, summary, split)
    result = {"split": split, "verified_method_turns": len(rows) * len(METHODS),
              "replayed_method_turns": replayed,
              "bootstrap": {"replicates": 3000, "seed": 20261130, "unit": "dialogue",
                            "interval": "95% paired percentile interval, weighted by turns"},
              "comparisons": {key: paired(rows, key) for key in ("recent2", "rewrite")}}
    target = OUTPUT / f"{split}_paired.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test"))
    print(json.dumps(analyze(parser.parse_args().split), indent=2))
