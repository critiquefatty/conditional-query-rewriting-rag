"""Replay the original 30-dialogue pilot and compare it with saved 1.5B results."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import time
from urllib.parse import urlsplit

from benchmark import (CACHE_DIR, METHOD_IDS, PROTOCOL, ROOT, Run, atomic_text,
                       compact, connect, load_split, metrics)
from multidoc_data import ARCHIVE_SHA256
from multidoc_eval import stratified_sample


MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"
RESULTS = ROOT / "results"
BASELINE = ROOT / "data" / "baseline_1p5b_turns.jsonl"
BASELINE_MODEL = "Qwen2.5-1.5B-Instruct-Q4_K_M"
SEED = 20261130
REPLICATES = 3000


def row_key(row):
    return row["domain"], row["dialogue_id"], row["turn_id"]


def read_baseline():
    rows = [json.loads(line) for line in BASELINE.read_text().splitlines()]
    by_key = {row_key(row): row for row in rows}
    original = json.loads((ROOT / "data" / "multidoc_results.json").read_text())
    assert original["model"] == BASELINE_MODEL
    assert len(rows) == len(by_key) == original["turn_count"] == 195
    original_ids = {d["id"] for d in original["dialogues"]}
    for dialogue in original["dialogues"]:
        for turn in dialogue["turns"]:
            row = by_key[dialogue["domain"], dialogue["id"], turn["turn_id"]]
            for old in turn["methods"]:
                method = row["methods"][old["id"]]
                assert method["query"] == old["query"]
                assert method["rank"] == old["rank"]
                assert method["hits"] == [hit["id"] for hit in old["hits"]]
    original_recent = json.loads((CACHE_DIR / "pilot_recent2_summary.json").read_text())
    recent = metrics(rows)["methods"]["recent2"]
    for statistic in ("hit1_count", "hit5_count", "mrr5"):
        assert math.isclose(recent[statistic], original_recent["metrics"]["recent2"][statistic])
    return by_key, original_ids


def verify_pair(before, after, passages):
    assert all(before[key] == after[key] for key in before if key != "methods")
    gold = {(source["doc_id"], source["span_id"]) for source in after["gold_refs"]}
    for name, arm in after["methods"].items():
        earlier = before["methods"][name]
        assert arm["history_turns"] == earlier["history_turns"]
        assert arm["query"].strip() and 0 <= len(arm["hits"]) <= 5
        rank = next((n for n, pid in enumerate(arm["hits"], 1)
                     if passages[pid]["domain"] == after["domain"]
                     and any((passages[pid]["doc_id"], s) in gold for s in passages[pid]["span_ids"])), None)
        assert rank == arm["rank"]
        if name in ("current", "concat"):
            assert all(arm[key] == earlier[key] for key in ("query", "hits", "rank"))


def percentile(values, q):
    ordered = sorted(values)
    i = (len(ordered) - 1) * q
    lo = math.floor(i)
    frac = i - lo
    return ordered[lo] * (1 - frac) + ordered[min(lo + 1, len(ordered) - 1)] * frac


def paired_report(before, after, method):
    groups = defaultdict(lambda: [0, 0, 0, 0.0])
    gained = lost = same_query = different_token_counts = 0
    for old, new in zip(before, after):
        previous, later = old["methods"][method], new["methods"][method]
        a, b = previous["rank"], later["rank"]
        gained += a is None and b is not None
        lost += a is not None and b is None
        same_query += previous["query"] == later["query"]
        different_token_counts += previous["history_tokens"] != later["history_tokens"]
        group = groups[(new["domain"], new["dialogue_id"])]
        group[0] += 1
        group[1] += int(b == 1) - int(a == 1)
        group[2] += int(b is not None) - int(a is not None)
        group[3] += (1 / b if b else 0) - (1 / a if a else 0)
    stats = tuple(groups.values())
    rng = random.Random(SEED)
    intervals = ([], [], [])
    for _ in range(REPLICATES):
        n, top1, top5, mrr = map(sum, zip(*rng.choices(stats, k=len(stats))))
        for history, score in zip(intervals, (top1, top5, mrr)):
            history.append(score / n)
    total, top1, top5, mrr = map(sum, zip(*stats))
    return {
        "hit1_difference": top1 / total, "hit5_difference": top5 / total, "mrr5_difference": mrr / total,
        "only_4b_hit5": gained, "only_1p5b_hit5": lost,
        "identical_query_turns": same_query, "different_history_token_counts": different_token_counts,
        "ci95": {field: [percentile(samples, q) for q in (.025, .975)]
                 for field, samples in zip(("hit1", "hit5", "mrr5"), intervals)},
    }


def run(args):
    before, ids = read_baseline()
    passages, all_dialogues = load_split("validation")
    chosen = stratified_sample(all_dialogues, 30, 42)
    assert {d["id"] for d in chosen} == ids
    index = {p["id"]: p for p in passages}
    start = time.monotonic()
    engine = Run(args, passages)
    evaluated = []
    with ThreadPoolExecutor(max_workers=args.workers, initializer=engine.init_worker) as executor:
        futures = [executor.submit(engine.evaluate, dialogue) for dialogue in chosen]
        for finished, future in enumerate(as_completed(futures), 1):
            evaluated.extend(future.result())
            if finished % 5 == 0:
                print(f"{finished}/30 dialogues, {len(evaluated)}/195 turns", flush=True)
    after = sorted(evaluated, key=row_key)
    assert len(after) == len({row_key(row) for row in after}) == len(before)
    baseline = [before[row_key(row)] for row in after]
    for old, new in zip(baseline, after):
        verify_pair(old, new, index)
    by_stratum = {}
    for name in sorted({row["stratum"] for row in after}):
        by_stratum[name] = {
            "1p5b": metrics([r for r in baseline if r["stratum"] == name]),
            "4b": metrics([r for r in after if r["stratum"] == name]),
        }
    with connect(engine.rewrite_path) as db:
        repairs = db.execute("SELECT count(*) FROM repairs WHERE run=?", (engine.signature,)).fetchone()[0]
    summary = {
        "split": "validation_pilot", "pilot_seed": 42, "dialogues": len(chosen),
        "archive_sha256": ARCHIVE_SHA256, "indexed_passages": len(passages), "protocol": PROTOCOL,
        "baseline_model": BASELINE_MODEL, "candidate_model": args.model, "elapsed_seconds": time.monotonic() - start,
        "all": {"1p5b": metrics(baseline), "4b": metrics(after)}, "by_stratum": by_stratum,
        "paired_bootstrap": {"unit": "dialogue", "seed": SEED, "replicates": REPLICATES},
        "paired_4b_minus_1p5b": {method: paired_report(baseline, after, method) for method in METHOD_IDS},
        "candidate_format_repairs": repairs,
    }
    prefix = "qwen4b_pilot" if args.model == MODEL else "qwen1p5b_cuda_replay"
    if args.replay_baseline:
        for block in (summary["all"], *summary["by_stratum"].values()):
            block["1p5b_cuda"] = block.pop("4b")
        checks = summary.pop("paired_4b_minus_1p5b")
        for item in checks.values():
            item["only_cuda_hit5"] = item.pop("only_4b_hit5")
        summary["paired_cuda_minus_original"] = checks
    atomic_text(RESULTS / (prefix + "_turns.jsonl"), "".join(compact(r) + "\n" for r in after))
    atomic_text(RESULTS / (prefix + "_summary.json"), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--replay-baseline", action="store_true", help="Repeat the 1.5B pilot with the same CUDA setup.")
    args = parser.parse_args()
    if urlsplit(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"} or args.workers < 1:
        parser.error("Choose a local endpoint and at least one worker.")
    args.model = BASELINE_MODEL if args.replay_baseline else MODEL
    args.split = "validation-pilot-1p5b-cuda" if args.replay_baseline else "validation-pilot-4b"
    run(args)
