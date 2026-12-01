"""Freeze, evaluate, and sample the held-out Qwen3-4B MultiDoc2Dial experiments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from benchmark import METHOD_IDS, OUTPUT_DIR, ROOT, atomic_text, compact, load_split, scored_turns
from compare_pilot import MODEL, row_key
from demo import chat_client, dataset_answer
from eval_answers import DOMAINS, STRATA, RUBRIC
from experiment2 import hit5_effect, read_jsonl, route_rows, route_metrics, summarize
from multidoc_data import ARCHIVE_SHA256
from multidoc_eval import BM25
from run_validation import coverage_rows


DEST = OUTPUT_DIR / "held_out"
METHODS = ("current", "recent2", "conditional")
CODES = "ABC"
SEED = 20261201
EXPECTED = {"first": 661, "continued": 2938, "switched": 736}
FREEZE = DEST / "frozen_protocol.json"
MISSING = "The retrieved passages do not provide enough information."


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, contents):
    atomic_text(path, json.dumps(contents, ensure_ascii=False, indent=2) + "\n")


def save_jsonl(path, rows):
    atomic_text(path, "".join(compact(row) + "\n" for row in rows))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def stable(*parts):
    return hashlib.sha256("\x1f".join(map(str, (SEED, *parts))).encode()).hexdigest()


def blind_methods(case_id):
    return dict(zip(CODES, sorted(METHODS, key=lambda name: stable("method", case_id, name))))


def select_inputs(dialogues):
    pools = defaultdict(list)
    for dialogue in dialogues:
        for turn, _, reply, group in scored_turns(dialogue):
            if group in STRATA and reply["da"] == "respond_solution":
                pools[dialogue["domain"], group].append(
                    {"domain": dialogue["domain"], "stratum": group, "dialogue_id": dialogue["id"],
                     "turn_id": turn["turn_id"]})
    result, used = [], set()
    for domain in DOMAINS:
        for group in STRATA:
            pool = sorted(pools[domain, group], key=lambda item: stable("sample", group, *row_key(item)))
            picked = [item for item in pool if item["dialogue_id"] not in used]
            # Several eligible turns can belong to one dialogue.
            by_dialogue = {}
            for item in picked:
                by_dialogue.setdefault(item["dialogue_id"], item)
            selected = list(by_dialogue.values())[:8]
            assert len(selected) == 8
            for item in selected:
                result.append({"id": f"E{len(result) + 1:02d}", **item})
                used.add(item["dialogue_id"])
    assert len(result) == len(used) == 64
    return result


def freeze():
    paths = [
        "benchmark.py", "multidoc_eval.py", "multidoc_data.py", "analyze_benchmark.py",
        "experiment2.py", "run_validation.py", "compare_pilot.py", "demo.py", "rag_core.py",
        "eval_answers.py", "test_experiments.py", "run_held_out.sh",
        "data/benchmark/validation_summary.json", "data/benchmark/experiment2/protocol.json",
        "data/benchmark/experiment2/conditional_summary.json", "results/weights.sha256",
    ]
    checks = {item: digest(ROOT / item) for item in paths}
    server_path = "runtime/build-b9938/bin/llama-server"
    checks[server_path] = digest(ROOT / os.getenv("RAG_LLAMA_SERVER", server_path))
    if FREEZE.exists():
        record = read_json(FREEZE)
        assert record["source_and_config_sha256"] == checks, "Frozen inputs changed."
        assert digest(DEST / "answer_sample.json") == record["sample_sha256"]
        print("Verified held-out protocol snapshot.", flush=True)
        return record
    assert not (OUTPUT_DIR / "test_turns.jsonl").exists() and not (OUTPUT_DIR / "test_summary.json").exists()
    validation = read_json(OUTPUT_DIR / "validation_summary.json")
    conditional = read_json(OUTPUT_DIR / "experiment2" / "conditional_summary.json")
    experiment2 = read_json(OUTPUT_DIR / "experiment2" / "protocol.json")
    assert validation["model"] == conditional["model"] == MODEL
    assert validation["all"]["turns"] == conditional["groups"]["all"]["turns"] == 4427
    assert experiment2["source_sha256"] == checks["experiment2.py"]
    assert conditional["selection_split"] == "validation" and conditional["selected_threshold"] == 0.0
    _, dialogues = load_split("test")
    assert len(dialogues) == len({d["id"] for d in dialogues}) == 661
    assert Counter(group for d in dialogues for _, _, _, group in scored_turns(d)) == EXPECTED
    selections = select_inputs(dialogues)
    sample = DEST / "answer_sample.json"
    save_json(sample, {"seed": SEED, "dialogue_act": "respond_solution", "cases": selections})
    record = {
        "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "model": MODEL, "archive_sha256": ARCHIVE_SHA256, "test_dialogues": 661,
        "test_stratum_counts": EXPECTED,
        "retrieval_methods": METHOD_IDS + ["conditional"],
        "rewrite_threshold": conditional["selected_threshold"],
        "rewrite_rule": "With available recent completed QA, rewrite if fewer than four distinct "
                        "non-stopword terms or a match to the existing POINTERS expression. "
                        "The threshold of 0 disables the low BM25 term-coverage trigger.",
        "primary": {"comparator": "recent2", "metrics": ["Hit@5", "rewrite calls per 100 turns"],
                    "retention_margin_percentage_points": 1,
                    "interval": "paired bootstrap across dialogues, 3000 replicates, seed 20261201"},
        "answers": {"methods": METHODS, "seed": SEED, "cases": len(selections),
                    "criteria": RUBRIC, "design": "8 distinct dialogues per domain and continuation group. "
                                                 "Shuffle method labels for each case. Fixed 4B reader."},
        "sample_sha256": digest(sample),
        "source_and_config_sha256": checks,
    }
    save_json(FREEZE, record)
    print(f"Frozen {record['frozen_at']}; picked {len(selections)} answer turns before model rankings.", flush=True)
    return record


def route(record):
    rank_path = OUTPUT_DIR / "test_turns.jsonl"
    original = read_jsonl(rank_path)
    legacy = read_json(OUTPUT_DIR / "test_summary.json")
    audit = read_json(OUTPUT_DIR / "test_paired.json")
    assert len(original) == len({row_key(row) for row in original}) == sum(EXPECTED.values()) == 4335
    assert legacy["model"] == MODEL and legacy["archive_sha256"] == ARCHIVE_SHA256
    assert legacy["all"]["turns"] == 4335 and legacy["dialogues"] == 661
    assert audit["verified_method_turns"] == 4335 * len(METHOD_IDS)
    corpus, _ = load_split("test")
    idx = BM25(corpus)
    features = {row_key(row): row for row in coverage_rows(original, corpus, idx.idf)}
    conditional = list(route_rows(original, features, record["rewrite_threshold"]))
    rows = []
    for baseline, candidate in zip(original, conditional):
        assert row_key(baseline) == row_key(candidate)
        candidate["methods"] = {**baseline["methods"], "conditional": candidate["methods"]["conditional"]}
        rows.append(candidate)
    groups = {"all": rows, **{name: [r for r in rows if r["stratum"] == name] for name in EXPECTED}}
    counters = Counter(row["reason"] for row in rows)
    assert not counters["low_coverage"]
    results = {}
    for name, group in groups.items():
        effect = hit5_effect(group, {"conditional": 1, "recent2": -1})
        summary = summarize(group, METHOD_IDS + ["conditional"])
        rates = route_metrics(group)
        old = legacy["all"] if name == "all" else legacy["by_stratum"][name]
        for method in METHOD_IDS:
            observed = summary["methods"][method]
            assert observed["hit5_count"] == old["methods"][method]["hit5_count"]
        results[name] = {**summary, "recent2_rewrite_rate": rates["fixed_recent2_rewrite_rate"],
                         "conditional_rewrite_rate": rates["conditional_rewrite_rate"],
                         "conditional_minus_recent2_hit5": effect}
    # Store only the chosen arm and route metadata; the five original arms remain in test_turns.jsonl.
    save_jsonl(DEST / "conditional_turns.jsonl", (
        {**r, "methods": {"conditional": r["methods"]["conditional"]}} for r in rows))
    report = {"model": MODEL, "split": "test", "dialogues": 661, "test_turns": 4335,
              "route_counts": counters, "frozen_protocol_sha256": digest(FREEZE),
              "groups": results, "baseline_audit": audit}
    save_json(DEST / "retrieval_summary.json", report)
    print("Held-out retrieval metrics verified and exported.", flush=True)


def generate_answers(args, record):
    inputs = read_json(DEST / "answer_sample.json")["cases"]
    keys = {row_key(item) for item in inputs}
    baseline = {row_key(r): r for r in read_jsonl(OUTPUT_DIR / "test_turns.jsonl") if row_key(r) in keys}
    conditional = {row_key(r): r for r in read_jsonl(DEST / "conditional_turns.jsonl") if row_key(r) in keys}
    assert baseline.keys() == conditional.keys() == keys
    corpus, dialogues = load_split("test")
    passages = {p["id"]: p for p in corpus}
    gold = {(p["domain"], p["doc_id"], s["id"]): s["text"] for p in corpus for s in p["spans"]}
    histories = {}
    for d in dialogues:
        for u, h, reply, group in scored_turns(d):
            key = d["domain"], d["id"], u["turn_id"]
            if key in keys:
                assert reply["da"] == "respond_solution"
                histories[key] = [item.copy() for item in h], group
    assert histories.keys() == keys

    def evaluate(case):
        key = row_key(case)
        row, routed = baseline[key], conditional[key]
        history, group = histories[key]
        assert group == row["stratum"] == routed["stratum"] == case["stratum"]
        refs = [{**r, "text": gold[row["domain"], r["doc_id"], r["span_id"]]} for r in row["gold_refs"]]
        arms = {**row["methods"], **routed["methods"]}
        responses = {}
        complete = chat_client(args.base_url, MODEL)
        for label, method in blind_methods(case["id"]).items():
            hits = [passages[n] for n in arms[method]["hits"]]
            method_row = {"id": method, "hits": hits}
            turn = {"question": row["question"], "prior_history": history, "methods": [method_row]}
            request = {"dialogue_id": row["dialogue_id"], "turn_index": 0, "method_id": method}
            view = {"dialogues": [{"id": row["dialogue_id"], "turns": [turn]}]}
            try:
                answer = dataset_answer(request, view, complete, MODEL)
            except RuntimeError as error:
                invalid = ("模型返回的回答格式有误。", "模型未给出有效证据序号。", "模型返回的回答为空。")
                if str(error) not in invalid:
                    raise
                answer = {"answer": "", "sources": [], "error": str(error)}
            answer.pop("model", None)
            responses[label] = {**answer, "visible_passages": [
                {"id": p["id"], "title": p["title"], "text": p["text"][:2000]} for p in hits
            ]}
        return {**case, "question": row["question"], "history": history,
                "reference_answer": row["reference_answer"], "gold": refs, "answers": responses}

    cases = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(evaluate, case) for case in inputs]
        for n, future in enumerate(as_completed(futures), 1):
            cases.append(future.result())
            if n % 8 == 0:
                print(f"Blind answer generation {n}/64 cases", flush=True)
    cases.sort(key=lambda row: row["id"])
    assert len(cases) == 64 and sum(len(c["answers"]) for c in cases) == 192
    save_json(DEST / "answers_blinded.json", {
        "rubric": record["answers"]["criteria"], "sample_sha256": record["sample_sha256"], "cases": cases})
    save_json(DEST / "ratings_template.json", {
        case["id"]: {label: {"accuracy": "", "citation": "", "abstention": "", "reason": ""}
                     for label in CODES} for case in cases})


def consolidate(ratings_path, reviewer):
    packet = read_json(DEST / "answers_blinded.json")
    ratings = read_json(Path(ratings_path))
    assert set(ratings) == {item["id"] for item in packet["cases"]}
    score = {m: {"accuracy": Counter(), "citation": Counter(), "abstention": Counter(), "joint_correct_supported": 0}
             for m in METHODS}
    result = []
    for case in packet["cases"]:
        assert set(ratings[case["id"]]) == set(CODES)
        evaluated = {}
        for label, method in blind_methods(case["id"]).items():
            response = case["answers"][label]
            vote = ratings[case["id"]][label]
            for field in RUBRIC:
                assert vote[field] in RUBRIC[field], (case["id"], label, field, vote[field])
                score[method][field][vote[field]] += 1
            assert vote["reason"].strip()
            assert bool(response["sources"]) == (vote["citation"] != "none")
            assert (response["answer"] == MISSING) == (vote["accuracy"] == "abstain")
            assert bool(response.get("error")) == (vote["accuracy"] == "generation_error")
            assert (vote["abstention"] != "na") == (vote["accuracy"] == "abstain")
            score[method]["joint_correct_supported"] += vote["accuracy"] == "correct" and vote["citation"] == "supported"
            evaluated[method] = {"blind_label": label, "review": vote, **response}
        result.append({**case, "answers": evaluated})
    save_json(DEST / "answers_reviewed.json", {"reviewer": reviewer, "turns": len(result), "rubric": RUBRIC,
              "totals": score, "cases": result})
    print(json.dumps(score, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "route", "answers", "consolidate"))
    parser.add_argument("--base-url", default="http://127.0.0.1:18771/v1")
    parser.add_argument("--ratings")
    parser.add_argument("--reviewer", default="Single AI-assisted blinded review")
    args = parser.parse_args()
    if urlsplit(args.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use a local model endpoint.")
    DEST.mkdir(parents=True, exist_ok=True)
    inputs = freeze()
    if args.stage == "route":
        route(inputs)
    elif args.stage == "answers":
        generate_answers(args, inputs)
    elif args.stage == "consolidate":
        consolidate(args.ratings, args.reviewer)
