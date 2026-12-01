"""Evaluate history selection and conditional rewriting on MultiDoc2Dial validation."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
from statistics import mean
import time

from analyze_benchmark import percentile
from benchmark import OUTPUT_DIR, RobustRewriter, Run, atomic_text, compact, load_split, score, scored_turns
from compare_pilot import MODEL, row_key
from multidoc_eval import BM25, POINTERS, choose_history, history_line, stratified_sample, tokens


DEST = OUTPUT_DIR / "experiment2"
SEED = 20261201
BOOTSTRAPS = 3000
CELLS = ("recent_full", "recent_sentence", "relevant_full", "relevant_sentence")
THRESHOLDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
MAX_HIT5_LOSS = 0.01
PROTOCOL = {
    "split": "validation",
    "model": MODEL,
    "seed": SEED,
    "ablation": {
        "dialogues": 120,
        "selection": "30 dialogues per domain, sampled before scoring",
        "cells": CELLS,
        "history": "Two completed QA pairs when available. Relevance uses the existing selector, "
                   "with recency backfill for unfilled positions. Present both orders chronologically.",
        "compression": "Select the one sentence with highest IDF-weighted overlap with the current question. "
                       "Use the first in a tie. Keep all user text and shared User/Assistant formatting.",
    },
    "routing": {
        "thresholds": THRESHOLDS,
        "short_distinct_terms": 4,
        "rule": "Rewrite if history exists and the question is short, matches the original POINTERS "
                "regex, or first-result IDF coverage is below the threshold.",
        "selection": "Within one percentage point of recent_full Hit@5, minimize rewrite rate then maximize Hit@5. "
                     "If no threshold meets that target, maximize Hit@5 then minimize rewrite rate.",
    },
    "latency": {"sample": "one fixed turn per ablation dialogue", "concurrency": 1, "prompt_cache": False,
                "order": "warm up before measurement; alternate fixed recent2 and conditional order",
                "scope": "history preparation, local chat call if routed, BM25 searches"},
}


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def save_json(name, data):
    atomic_text(DEST / name, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_jsonl(name, rows):
    atomic_text(DEST / name, "".join(compact(row) + "\n" for row in rows))


def write_protocol():
    record = {**PROTOCOL, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path = DEST / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(record)):
        raise RuntimeError("Experiment protocol changed; the recorded run needs a new output location.")
    save_json(path.name, record)


def completed_pairs(history):
    return [pair for pair in history if pair["question"] and pair["answer"]]


def relevant_pairs(question, pairs, idf):
    requested = {entry["turn"] for entry in choose_history(question, pairs, idf)}
    for pair in reversed(pairs):
        if len(requested) == min(2, len(pairs)):
            break
        requested.add(pair["turn"])
    return [pair for pair in pairs if pair["turn"] in requested]


def short_answer(question_terms, answer, idf):
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    return max(sentences, key=lambda sentence: sum(
        idf.get(term, 0.0) for term in sorted(question_terms.intersection(tokens(sentence)))))


def build_context(question, pairs, idf, compressed):
    if not compressed:
        return "\n".join(map(history_line, pairs))
    terms = set(tokens(question))
    return "\n".join(history_line(
        {**pair, "answer": short_answer(terms, pair["answer"], idf)}
    ) for pair in pairs)


def summarize(rows, names):
    stats = {}
    for name in names:
        arms = [row["methods"][name] for row in rows]
        ranks = [arm["rank"] for arm in arms]
        stats[name] = {
            "hit1": ranks.count(1) / len(rows), "hit5": sum(rank is not None for rank in ranks) / len(rows),
            "hit5_count": sum(rank is not None for rank in ranks),
            "mrr5": mean(1 / rank if rank else 0 for rank in ranks),
            "mean_history_tokens": mean(arm["history_tokens"] for arm in arms),
        }
    return {"turns": len(rows), "methods": stats}


def hit5_effect(rows, weights):
    groups = defaultdict(lambda: [0, 0.0])
    for row in rows:
        key = row["domain"], row["dialogue_id"]
        groups[key][0] += 1
        groups[key][1] += sum(weight for name, weight in weights.items() if row["methods"][name]["rank"])
    data = list(groups.values())
    rng = random.Random(SEED)
    samples = []
    for _ in range(BOOTSTRAPS):
        n, change = map(sum, zip(*rng.choices(data, k=len(data))))
        samples.append(change / n)
    return {"difference": sum(row[1] for row in data) / len(rows),
            "ci95": [percentile(samples, q) for q in (.025, .975)]}


def ablation(args, corpus, dialogues, prior):
    chosen = stratified_sample(dialogues, 120, SEED)
    engine = Run(args, corpus)

    def evaluate(dialogue):
        rows = []
        for turn, history, following, group in scored_turns(dialogue):
            question = turn["text"]
            key = dialogue["domain"], dialogue["id"], turn["turn_id"]
            source = prior[key]
            pairs = completed_pairs(history)
            recent = pairs[-2:]
            relevant = relevant_pairs(question, pairs, engine.index.idf)
            assert len(recent) == len(relevant) == min(2, len(pairs))
            refs = {(ref["doc_id"], ref["span_id"]) for ref in following["refs"]}
            arms = {}
            for name, selected, compressed in zip(CELLS, (recent, recent, relevant, relevant),
                                                 (False, True, False, True)):
                context = build_context(question, selected, engine.index.idf, compressed)
                query = engine.local.rewrite(question, context)
                ranked = engine.index.search(query)
                arms[name] = {"query": query, "rank": score(ranked, dialogue["domain"], refs),
                              "hits": [p["id"] for p, _ in ranked],
                              "history_tokens": engine.token_count(context),
                              "history_turns": [pair["turn"] for pair in selected]}
            assert arms["recent_full"] == source["methods"]["recent2"], key
            rows.append({"domain": key[0], "dialogue_id": key[1], "turn_id": key[2],
                         "stratum": group, "available_pairs": len(pairs),
                         "changed_pair_selection": [h["turn"] for h in recent] != [h["turn"] for h in relevant],
                         "question": question, "methods": arms})
        return rows

    evaluated = []
    with ThreadPoolExecutor(max_workers=args.workers, initializer=engine.init_worker) as pool:
        tasks = [pool.submit(evaluate, dialogue) for dialogue in chosen]
        for n, task in enumerate(as_completed(tasks), 1):
            evaluated.extend(task.result())
            if n % 10 == 0:
                print(f"Ablation {n}/120 dialogues, {len(evaluated)} turns", flush=True)
    expected = sum(1 for d in chosen for _ in scored_turns(d))
    rows = sorted(evaluated, key=row_key)
    assert len(rows) == len({row_key(row) for row in rows}) == expected
    contrasts = {
        "relevant_minus_recent_full": {"relevant_full": 1, "recent_full": -1},
        "relevant_minus_recent_sentence": {"relevant_sentence": 1, "recent_sentence": -1},
        "sentence_minus_full_recent": {"recent_sentence": 1, "recent_full": -1},
        "sentence_minus_full_relevant": {"relevant_sentence": 1, "relevant_full": -1},
        "main_effect_selection": dict(zip(CELLS, (-.5, -.5, .5, .5))),
        "main_effect_compression": dict(zip(CELLS, (-.5, .5, -.5, .5))),
        "interaction": dict(zip(CELLS, (1, -1, -1, 1))),
    }
    groups = {
        "all": rows,
        "continued": [row for row in rows if row["stratum"] == "continued"],
        "switched": [row for row in rows if row["stratum"] == "switched"],
        "at_least_three_pairs": [row for row in rows if row["available_pairs"] >= 3],
        "different_pair_selection": [row for row in rows if row["changed_pair_selection"]],
    }
    with sqlite3.connect(engine.rewrite_path) as db:
        repairs = db.execute("SELECT count(*) FROM repairs WHERE run=?", (engine.signature,)).fetchone()[0]
    summary = {
        "model": MODEL, "dialogues": len(chosen), "verified_recent2_turns": len(rows), "format_repairs": repairs,
        "groups": {k: {**summarize(group, CELLS),
                       "paired_hit5_effects": {name: hit5_effect(group, w) for name, w in contrasts.items()}}
                   for k, group in groups.items() if group},
    }
    save_jsonl("ablation_turns.jsonl", rows)
    save_json("ablation_summary.json", summary)


def route_reason(question, has_history, feature, threshold):
    if not has_history:
        return "no_history"
    if feature["distinct_current_terms"] < 4:
        return "short"
    if POINTERS.search(question):
        return "pointer"
    if feature["current_top1_idf_coverage"] < threshold:
        return "low_coverage"
    return "use_current"


def requires_rewrite(reason):
    return reason in ("short", "pointer", "low_coverage")


def route_rows(original, features, threshold):
    for row in original:
        reason = route_reason(row["question"], bool(row["methods"]["recent2"]["history_turns"]),
                              features[row_key(row)], threshold)
        source = "recent2" if requires_rewrite(reason) else "current"
        yield {"domain": row["domain"], "dialogue_id": row["dialogue_id"], "turn_id": row["turn_id"],
               "stratum": row["stratum"], "route": source, "reason": reason,
               "methods": {"current": row["methods"]["current"], "recent2": row["methods"]["recent2"],
                           "conditional": row["methods"][source]}}


def route_metrics(rows):
    report = summarize(rows, ("current", "recent2", "conditional"))
    report["conditional_rewrite_rate"] = mean(row["route"] == "recent2" for row in rows)
    report["fixed_recent2_rewrite_rate"] = mean(bool(row["methods"]["recent2"]["history_turns"]) for row in rows)
    return report


def tune(original, features):
    expected = {row_key(row) for row in original}
    assert len(original) == len(expected) == len(features) == 4427 and features.keys() == expected
    for row in original:
        hits = row["methods"]["current"]["hits"]
        assert features[row_key(row)]["current_top1_id"] == (hits[0] if hits else None)
    sweep = []
    for threshold in THRESHOLDS:
        rows = list(route_rows(original, features, threshold))
        result = route_metrics(rows)
        result["threshold"] = threshold
        result["within_target"] = (result["methods"]["conditional"]["hit5"]
                                   >= result["methods"]["recent2"]["hit5"] - MAX_HIT5_LOSS)
        sweep.append(result)
    eligible = [point for point in sweep if point["within_target"]]
    if eligible:
        winner = min(eligible, key=lambda p: (
            p["conditional_rewrite_rate"], -p["methods"]["conditional"]["hit5"], p["threshold"]))
    else:
        winner = min(sweep, key=lambda p: (
            -p["methods"]["conditional"]["hit5"], p["conditional_rewrite_rate"], p["threshold"]))
    rows = list(route_rows(original, features, winner["threshold"]))
    groups = {"all": rows, **{label: [row for row in rows if row["stratum"] == label]
                             for label in ("first", "continued", "switched")}}
    summary = {"model": MODEL, "selection_split": "validation", "target_met": bool(eligible),
               "selected_threshold": winner["threshold"], "sweep": sweep,
               "groups": {k: {**route_metrics(group), "conditional_minus_recent2_hit5":
                              hit5_effect(group, {"conditional": 1, "recent2": -1})}
                          for k, group in groups.items()}}
    save_jsonl("conditional_turns.jsonl", rows)
    save_json("conditional_summary.json", summary)
    print(f"Conditional rewrite threshold {winner['threshold']}; calibration target met: {bool(eligible)}", flush=True)


def raw_feature(question, ranked, idf):
    all_terms = set(tokens(question))
    present = set()
    if ranked:
        passage = ranked[0][0]
        present = all_terms.intersection(tokens(passage["title"] + " " + passage["text"]))
    total = sum(idf.get(term, 0.0) for term in sorted(all_terms))
    covered = sum(idf.get(term, 0.0) for term in sorted(present))
    return {"distinct_current_terms": len(all_terms),
            "current_top1_idf_coverage": covered / total if total else 0.0}


def time_retrieval(args, corpus, dialogues, features):
    threshold = json.loads((DEST / "conditional_summary.json").read_text())["selected_threshold"]
    index = BM25(corpus)
    rng = random.Random(SEED)
    sample = []
    chosen = stratified_sample(dialogues, 120, SEED)
    for dialogue in chosen:
        turns = [(turn, [h.copy() for h in history], group)
                 for turn, history, _, group in scored_turns(dialogue)]
        turn, history, group = rng.choice(turns)
        sample.append(((dialogue["domain"], dialogue["id"], turn["turn_id"]), turn["text"], history, group))
    rng.shuffle(sample)

    def retrieval(method, item):
        key, question, history, _ = item
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE repairs (run TEXT, key TEXT, PRIMARY KEY (run, key))")
            rewrite = RobustRewriter(args.base_url, MODEL, db, "validation-latency")
            start = time.perf_counter_ns()
            pairs = completed_pairs(history)[-2:]
            use_history = bool(pairs)
            if method == "conditional":
                initial = index.search(question)
                observed = raw_feature(question, initial, index.idf)
                reason = route_reason(question, use_history, observed, threshold)
                use_history = requires_rewrite(reason)
                if not use_history:
                    result = initial
            if use_history:
                result = index.search(rewrite(question, build_context(question, pairs, index.idf, False)))
            elif method == "recent2":
                result = index.search(question)
            elapsed = (time.perf_counter_ns() - start) / 1e6
        if method == "conditional":
            assert observed == {key: features[item[0]][key] for key in observed}
        return {"ms": elapsed, "rewrote": use_history, "hits": [passage["id"] for passage, _ in result]}

    warm = next(item for item in sample if completed_pairs(item[2]))
    for method in ("recent2", "conditional", "recent2", "conditional"):
        retrieval(method, warm)
    rows = []
    for i, item in enumerate(sample):
        order = ("recent2", "conditional") if i % 2 == 0 else ("conditional", "recent2")
        timed = {name: retrieval(name, item) for name in order}
        rows.append({"key": item[0], "stratum": item[3], "methods": timed})
        if (i + 1) % 30 == 0:
            print(f"Latency {i + 1}/120 paired turns", flush=True)
    result = {"sample_turns": len(rows), "concurrency": 1, "prompt_cache": False,
              "by_stratum": {label: sum(r["stratum"] == label for r in rows)
                             for label in ("first", "continued", "switched")}, "methods": {}}
    for method in ("recent2", "conditional"):
        values = [r["methods"][method]["ms"] for r in rows]
        result["methods"][method] = {"mean_ms": mean(values), "p50_ms": percentile(values, .5),
                                     "p95_ms": percentile(values, .95),
                                     "rewrite_calls": sum(r["methods"][method]["rewrote"] for r in rows)}
    save_jsonl("latency_turns.jsonl", rows)
    save_json("latency_summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("route", "ablation", "latency"))
    parser.add_argument("--port", type=int, default=18771)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.workers < 1:
        parser.error("Choose a valid port and a positive worker count.")
    args.base_url, args.model, args.split = f"http://127.0.0.1:{args.port}/v1", MODEL, "validation-ablation"
    DEST.mkdir(parents=True, exist_ok=True)
    write_protocol()
    baseline = json.loads((OUTPUT_DIR / "validation_summary.json").read_text())
    assert baseline["model"] == MODEL and baseline["all"]["turns"] == 4427
    original = read_jsonl(OUTPUT_DIR / "validation_turns.jsonl")
    features = {row_key(r): r for r in read_jsonl(OUTPUT_DIR / "validation_raw_query_features.jsonl")}
    if args.stage == "route":
        tune(original, features)
    else:
        corpus, dialogues = load_split("validation")
        if args.stage == "ablation":
            ablation(args, corpus, dialogues, {row_key(row): row for row in original})
        else:
            time_retrieval(args, corpus, dialogues, features)
