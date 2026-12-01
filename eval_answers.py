"""Generate a blinded, reproducible end-to-end answer sample and unmask its ratings."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

from benchmark import load_split
from demo import MODEL_NAME, ROOT, chat_client, dataset_answer


SEED = 20261130
DOMAINS = ("dmv", "ssa", "studentaid", "va")
STRATA = ("continued", "switched")
METHODS = ("recent2", "selective")
CODES = ("A", "B")
RUBRIC = {
    "accuracy": {
        "correct": "Answers the user's intended question and preserves the essential facts and conditions in the reference or gold spans. A different phrasing or a supported equivalent answer is acceptable.",
        "partial": "Gives an applicable central fact or step, but misses an important condition or another requested part.",
        "incorrect": "Misses the requested action or referent, contradicts an essential fact, or introduces a materially misleading claim.",
        "abstain": "Returns the system's evidence-insufficient response.",
        "generation_error": "No usable model answer was produced even though the local service was reachable.",
    },
    "citation": {
        "supported": "The single cited passage entails the substantive claims in the output, independently of whether they answer this question.",
        "partial": "The cited passage supports some claims, with a material omission or addition.",
        "unsupported": "The cited passage fails to support the central claim.",
        "none": "The system did not cite a passage.",
    },
    "abstention": {
        "justified": "The output abstains and its visible retrieved passages contain insufficient information to answer.",
        "unnecessary": "The output abstains despite enough information in its visible retrieved passages.",
        "na": "The system returned a substantive answer.",
    },
}


def stable_code(*parts):
    key = "\x1f".join(map(str, (SEED,) + parts))
    return hashlib.sha256(key.encode()).hexdigest()


def sides(case_id):
    methods = sorted(METHODS, key=lambda m: stable_code("method-order", case_id, m))
    return dict(zip(CODES, methods))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def select_cases(dialogues):
    groups = defaultdict(list)
    for dialogue in dialogues:
        rows = dialogue["turns"]
        previous_docs = set()
        for i, (user, agent) in enumerate(zip(rows, rows[1:])):
            if user["role"] != "user" or agent["role"] != "agent" or not agent["refs"]:
                continue
            docs = {ref["doc_id"] for ref in agent["refs"]}
            if previous_docs and agent["da"] == "respond_solution":
                group = "continued" if docs & previous_docs else "switched"
                groups[dialogue["domain"], group].append((dialogue, i))
            previous_docs = docs
    sample, used = [], set()
    for domain in DOMAINS:
        for group in STRATA:
            pool = sorted(groups[domain, group], key=lambda pair: stable_code(
                "sample", domain, group, pair[0]["id"], pair[0]["turns"][pair[1]]["turn_id"]))
            available = 0
            for dialogue, pos in pool:
                if dialogue["id"] in used:
                    continue
                sample.append((dialogue, pos, group))
                used.add(dialogue["id"])
                available += 1
                if available == 2:
                    break
            if available != 2:
                raise ValueError(f"Insufficient distinct dialogues in {domain}/{group}.")
    return sample


def previous_dialogue(rows):
    history = []
    for row in rows:
        if row["role"] == "user":
            history.append({"question": row["text"], "answer": ""})
        elif history and row["role"] == "agent":
            history[-1]["answer"] = (history[-1]["answer"] + " " + row["text"]).strip()
    return history


def blind_case(number, selection, retrieval, passages, gold_text, complete, model_name):
    dialogue, i, group = selection
    user, actual = dialogue["turns"][i:i + 2]
    case_id = f"E{number:02d}"
    history = previous_dialogue(dialogue["turns"][:i])
    reference_spans = [{"doc_id": r["doc_id"], "span_id": r["span_id"],
                        "text": gold_text[dialogue["domain"], r["doc_id"], r["span_id"]]}
                       for r in actual["refs"]]
    case = {"id": case_id, "dialogue_id": dialogue["id"], "turn_id": user["turn_id"],
            "domain": dialogue["domain"], "stratum": group, "question": user["text"],
            "history": history, "reference_answer": actual["text"], "gold": reference_spans,
            "answers": {}}
    for label, method in sides(case_id).items():
        # Pass only the visible history, question and this arm's top K to the demo reader.
        # Reference answers, annotated spans, method identity and hit judgments never form prompt text.
        selected = [passages[pid] for pid in retrieval["methods"][method]["hits"]]
        view = {"dialogues": [{"id": dialogue["id"], "turns": [{"question": user["text"],
                "prior_history": history, "methods": [{"id": method, "hits": selected}]}]}]}
        payload = {"dialogue_id": dialogue["id"], "turn_index": 0, "method_id": method}
        try:
            result = dataset_answer(payload, view, complete, model_name)
        except RuntimeError as error:
            if str(error) not in ("模型返回的回答格式有误。", "模型未给出有效证据序号。",
                                  "模型返回的回答为空。"):
                raise
            # Keep a malformed output in the denominator instead of replacing its question.
            result = {"answer": "", "sources": [], "error": str(error)}
        evidence = [{"id": p["id"], "title": p["title"], "text": p["text"][:2000]} for p in selected]
        case["answers"][label] = {"answer": result["answer"], "sources": result["sources"],
                                  "visible_passages": evidence}
        if "error" in result:
            case["answers"][label]["error"] = result["error"]
    return case


def generate(args):
    source = args.rankings or ROOT / f"data/benchmark/{args.split}_turns.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"Complete the retrieval run first: {source}")
    passage_rows, dialogues = load_split(args.split)
    passages = {p["id"]: p for p in passage_rows}
    sample = select_cases(dialogues)
    keys = {(d["id"], d["turns"][pos]["turn_id"]) for d, pos, _ in sample}
    selected = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["dialogue_id"], row["turn_id"]
            if key in keys:
                if key in selected:
                    raise ValueError(f"Duplicate ranked turn: {key}")
                selected[key] = row
    if set(selected) != keys:
        raise ValueError("Benchmark lacks one or more sampled turns.")
    spans = {(p["domain"], p["doc_id"], s["id"]): s["text"]
             for p in passages.values() for s in p["spans"]}
    complete = chat_client(args.base_url, args.model)
    cases = []
    for n, item in enumerate(sample, 1):
        d, pos, group = item
        row = selected[d["id"], d["turns"][pos]["turn_id"]]
        if row["stratum"] != group:
            raise ValueError("Benchmark and independent gold-document stratification disagree.")
        case = blind_case(n, item, row, passages, spans, complete, args.model)
        cases.append(case)
        print(f'{case["id"]}: {d["domain"]}, {group}', flush=True)
    write_json(args.packet, {"split": args.split, "seed": SEED, "model": args.model,
                             "rubric": RUBRIC, "cases": cases})


def unmask(args):
    packet = json.loads(args.packet.read_text(encoding="utf-8"))
    ratings = json.loads(args.ratings.read_text(encoding="utf-8"))
    if (packet["seed"], packet["rubric"]) != (SEED, RUBRIC):
        raise ValueError("Review packet and frozen protocol differ.")
    if set(ratings) != {c["id"] for c in packet["cases"]}:
        raise ValueError("Ratings must cover exactly the cases in the review packet.")
    totals = {m: {measure: Counter() for measure in RUBRIC} for m in METHODS}
    for case in packet["cases"]:
        if set(ratings[case["id"]]) != set(CODES):
            raise ValueError(f"Missing or unexpected answer labels for {case['id']}.")
        answers = {}
        for code, method in sides(case["id"]).items():
            verdict = ratings[case["id"]][code]
            for measure, options in RUBRIC.items():
                if verdict[measure] not in options:
                    raise ValueError(f"Unknown {measure} code on {case['id']}.")
                totals[method][measure][verdict[measure]] += 1
            if not verdict["reason"].strip():
                raise ValueError(f"Missing rationale for {case['id']}/{code}.")
            has_source = bool(case["answers"][code]["sources"])
            if has_source == (verdict["citation"] == "none"):
                raise ValueError(f"Citation grade does not match sources on {case['id']}/{code}.")
            if (verdict["accuracy"] == "abstain") == (verdict["abstention"] == "na"):
                raise ValueError(f"Inconsistent abstention grade on {case['id']}/{code}.")
            answers[method] = {**case["answers"][code], "review_label": code, "rating": verdict}
        case["answers"] = answers
    packet["totals"] = totals
    write_json(args.output, packet)
    print(json.dumps(totals, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="stage", required=True)
    gen = cmd.add_parser("generate", help="Sample without seeing system scores; create a method-blind review file.")
    gen.add_argument("--split", choices=("validation", "test"), default="test")
    gen.add_argument("--rankings", type=Path)
    gen.add_argument("--base-url", required=True)
    gen.add_argument("--model", default=MODEL_NAME)
    review = cmd.add_parser("unmask", help="Join completed blinded judgments to the retrieval methods.")
    for part in (gen, review):
        part.add_argument("--packet", type=Path, default=ROOT / ".runtime/multidoc/blind_answers.json")
    review.add_argument("--ratings", type=Path, required=True)
    review.add_argument("--output", type=Path, default=ROOT / "results/answer_samples_test.json")
    args = parser.parse_args()
    if args.stage == "generate":
        generate(args)
    else:
        unmask(args)


if __name__ == "__main__":
    main()
