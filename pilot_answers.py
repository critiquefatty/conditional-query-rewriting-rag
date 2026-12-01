"""Generate a small, paired answer sample from the original pilot."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from benchmark import atomic_text, load_split, scored_turns
from compare_pilot import BASELINE, BASELINE_MODEL, MODEL, RESULTS, row_key
from demo import chat_client, dataset_answer


METHOD = "recent2"
SEED = 20261201


def stable(*parts):
    return hashlib.sha256("\x1f".join(map(str, (SEED, *parts))).encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def samples():
    groups = defaultdict(list)
    for row in read_rows(BASELINE):
        if row["stratum"] != "first" and row["dialogue_act"] == "respond_solution":
            groups[row["domain"], row["stratum"]].append(row)
    assert len(groups) == 8
    selected = []
    seen = set()
    for key, rows in sorted(groups.items()):
        row = next(entry for entry in sorted(rows, key=lambda entry: stable(*row_key(entry)))
                   if entry["dialogue_id"] not in seen)
        seen.add(row["dialogue_id"])
        selected.append(row)
    return selected


def generate(args):
    replay = args.arm == "original"
    model = BASELINE_MODEL if replay else MODEL
    name = "qwen1p5b_cuda_replay_turns.jsonl" if replay else "qwen4b_pilot_turns.jsonl"
    source = RESULTS / name
    ranks = {row_key(row): row for row in read_rows(source)}
    passages, dialogues = load_split("validation")
    selected = samples()
    selected_ids = {row["dialogue_id"] for row in selected}
    by_id = {(d["domain"], d["id"], turn["turn_id"]): [item.copy() for item in history]
             for d in dialogues if d["id"] in selected_ids
             for turn, history, _, _ in scored_turns(d)}
    passage_by_id = {p["id"]: p for p in passages}
    spans = {(p["domain"], p["doc_id"], s["id"]): s["text"] for p in passages for s in p["spans"]}
    complete = chat_client(args.base_url, model)

    def answer(original):
        key = row_key(original)
        row = ranks[key]
        history = by_id[key]
        hits = [passage_by_id[pid] for pid in row["methods"][METHOD]["hits"]]
        payload = {"dialogue_id": row["dialogue_id"], "turn_index": 0, "method_id": METHOD}
        turn = {"question": row["question"], "prior_history": history, "methods": [{"id": METHOD, "hits": hits}]}
        view = {"dialogues": [{"id": row["dialogue_id"], "turns": [turn]}]}
        try:
            result = dataset_answer(payload, view, complete, model)
        except RuntimeError as exc:
            if str(exc) not in ("模型返回的回答格式有误。", "模型未给出有效证据序号。", "模型返回的回答为空。"):
                raise
            result = {"answer": "", "sources": [], "error": str(exc)}
        cited = next((p["text"][:2000] for p in hits if result["sources"] and
                      p["id"] == result["sources"][0]["id"]), None)
        refs = [spans[(row["domain"], item["doc_id"], item["span_id"])] for item in row["gold_refs"]]
        return {"case": {"key": list(key), "stratum": row["stratum"], "question": row["question"],
                         "history": history, "reference": row["reference_answer"], "gold_texts": refs},
                "response": {"answer": result["answer"], "cited_text": cited, "error": result.get("error"),
                             "rank": row["methods"][METHOD]["rank"]}}

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(answer, selected))
    atomic_text(RESULTS / f"answer_{args.arm}.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(result)} pilot answers for {model}.")


def arm_order(case_id):
    return sorted(("original", "candidate"), key=lambda arm: stable(case_id, arm))


def blind():
    original = json.loads((RESULTS / "answer_original.json").read_text())
    candidate = json.loads((RESULTS / "answer_candidate.json").read_text())
    rows = []
    for seq, (a, b) in enumerate(zip(original, candidate), 1):
        assert a["case"] == b["case"]
        data = {"original": a["response"], "candidate": b["response"]}
        outputs = {label: {k: v for k, v in data[arm].items() if k != "rank"}
                   for label, arm in zip(("A", "B"), arm_order(seq))}
        rows.append({"id": seq, **a["case"], "outputs": outputs})
    assert len(rows) == len(original) == len(candidate) == 8
    atomic_text(RESULTS / "answer_blinded.json", json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("generate")
    serve.add_argument("--arm", choices=("original", "candidate"), required=True)
    serve.add_argument("--base-url", required=True)
    sub.add_parser("blind")
    args = parser.parse_args()
    generate(args) if args.mode == "generate" else blind()
