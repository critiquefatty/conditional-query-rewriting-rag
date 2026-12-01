"""Run the full MultiDoc2Dial validation set with the verified 4B pilot settings."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time

from analyze_benchmark import analyze, verify
from benchmark import (OUTPUT_DIR, PROTOCOL, Run, atomic_text, compact, connect,
                       load_split, metrics, scored_turns)
from compare_pilot import MODEL, RESULTS, row_key
from multidoc_data import ARCHIVE_SHA256
from multidoc_eval import tokens


def verify_pilot(rows):
    reference = (RESULTS / "qwen4b_pilot_turns.jsonl").read_text().splitlines()
    by_key = {row_key(row): row for row in rows}
    assert len(reference) == 195
    for line in reference:
        saved = json.loads(line)
        assert by_key[row_key(saved)] == saved, row_key(saved)
    return len(reference)


def coverage_rows(rows, corpus, idf):
    passages = {p["id"]: p for p in corpus}
    for row in rows:
        terms = set(tokens(row["question"]))
        weight = sum(idf.get(term, 0.0) for term in sorted(terms))
        hits = row["methods"]["current"]["hits"]
        matched = set()
        if hits:
            p = passages[hits[0]]
            matched = terms.intersection(tokens(p["title"] + " " + p["text"]))
        covered = sum(idf.get(term, 0.0) for term in sorted(matched))
        yield {"domain": row["domain"], "dialogue_id": row["dialogue_id"],
               "turn_id": row["turn_id"], "current_top1_id": hits[0] if hits else None,
               "current_top1_idf_coverage": covered / weight if weight else 0.0,
               "distinct_current_terms": len(terms)}


def evaluate(args):
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    passages, dialogues = load_split(args.split)
    expected = sum(1 for d in dialogues for _ in scored_turns(d))
    assert (len(dialogues), expected, len(passages)) == (661, 4427, 4608)
    engine = Run(args, passages)
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers, initializer=engine.init_worker) as executor:
        pending = [executor.submit(engine.evaluate, d) for d in dialogues]
        try:
            for n, future in enumerate(as_completed(pending), 1):
                rows.extend(future.result())
                if n % 10 == 0 or n == len(dialogues):
                    elapsed_min = (time.monotonic() - start) / 60
                    print(f"{n}/{len(dialogues)} dialogues, {len(rows)}/{expected} turns, {elapsed_min:.1f} min",
                          flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    rows.sort(key=row_key)
    assert len(rows) == len({row_key(row) for row in rows}) == expected
    pilot_count = None if args.skip_pilot_verification else verify_pilot(rows)
    with connect(engine.rewrite_path) as db:
        repairs = db.execute("SELECT count(*) FROM repairs WHERE run=?", (engine.signature,)).fetchone()[0]
    summary = {
        "split": args.split, "model": args.model, "archive_sha256": ARCHIVE_SHA256,
        "protocol": PROTOCOL, "run_signature": engine.signature, "dialogues": len(dialogues),
        "indexed_passages": len(passages), "elapsed_seconds": time.monotonic() - start,
        "pilot_turns_verified": pilot_count, "unique_format_repairs": repairs, "all": metrics(rows),
    }
    for field in ("stratum", "domain"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        summary["by_" + field] = {name: metrics(group) for name, group in sorted(groups.items())}
    verify(rows, summary, args.split)
    prefix = OUTPUT_DIR / args.split
    atomic_text(prefix.with_name(prefix.name + "_turns.jsonl"), "".join(compact(row) + "\n" for row in rows))
    atomic_text(prefix.with_name(prefix.name + "_raw_query_features.jsonl"),
                "".join(compact(row) + "\n" for row in coverage_rows(rows, passages, engine.index.idf)))
    atomic_text(prefix.with_name(prefix.name + "_summary.json"), json.dumps(summary, indent=2) + "\n")
    paired = analyze(args.split)
    print(json.dumps({"overall": summary["all"], "verification": paired}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=18771, type=int)
    parser.add_argument("--workers", default=24, type=int)
    parser.add_argument("--skip-pilot-verification", action="store_true",
                        help="Run without the original per-turn 4B pilot archive.")
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and args.workers > 0):
        parser.error("Choose a valid port and at least one worker.")
    args.split = "validation"
    args.model = MODEL
    args.base_url = f"http://127.0.0.1:{args.port}/v1"
    evaluate(args)
