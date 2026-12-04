"""Replay three zero-rewrite history profiles against the upstream span scorer."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from benchmark import score, scored_turns
from compare_chunking import structure_passages
from multidoc_data import ensure_archive, read_dialogue, verify_archive
from multidoc_eval import BM25

from .model import BCARScale, ScaleIndex


def load_archive(path, split):
    with ZipFile(path) as archive:
        docs = json.loads(archive.read("multidoc2dial/multidoc2dial_doc.json"))["doc_data"]
        groups = json.loads(archive.read(f"multidoc2dial/multidoc2dial_dial_{split}.json"))["dial_data"]
    passages = [p for domain, group in docs.items() for doc in group.values()
                for p in structure_passages(domain, doc)]
    dialogues = [read_dialogue(domain, item) for domain, items in groups.items() for item in items]
    return BM25(passages), dialogues


def exchanges(turns):
    question = None
    answers = []
    for turn in turns:
        if turn["role"] == "user":
            if question is not None:
                yield question, " ".join(answers).strip()
            question, answers = turn, []
        elif question is not None and turn["role"] == "agent":
            answers.append(turn["text"])
    if question is not None:
        yield question, " ".join(answers).strip()


def retrieved_stream(index, user_questions, profile):
    state = BCARScale.from_profile(index, profile)
    for turn_id, text in user_questions:
        result = state.retrieve(text)
        ranking = result.rank()
        state.observe_retrieved(result, profile["source"])
        yield turn_id, ranking


def answer_stream(index, turns, profile):
    state = BCARScale.from_profile(index, profile)
    for turn, answer in exchanges(turns):
        result = state.retrieve(turn["text"])
        yield turn["turn_id"], result.rank()
        if answer:
            state.observe_text(result, turn["text"], answer)


def evaluate(bm25, dialogues):
    index = ScaleIndex(bm25)
    profiles = json.loads(Path(__file__).with_name("profiles.json").read_text(encoding="utf-8"))
    ranks = defaultdict(list)
    for dialogue in dialogues:
        turns = dialogue["turns"]
        users = [(t["turn_id"], t["text"]) for t in turns if t["role"] == "user"]
        predictions = {"raw": {i: bm25.search(q) for i, q in users}}
        for name, profile in profiles.items():
            stream = (retrieved_stream(index, users, profile) if name == "retrieved"
                      else answer_stream(index, turns, profile))
            predictions[name] = {i: [(bm25.passages[p], 0) for p in ranking] for i, ranking in stream}
        for turn, _, reply, _ in scored_turns(dialogue):
            refs = {(r["doc_id"], r["span_id"]) for r in reply["refs"]}
            for name, by_turn in predictions.items():
                rank = score(by_turn[turn["turn_id"]], dialogue["domain"], refs)
                ranks[name].append(rank or 0)
    return {name: {"turns": len(seq), "hits": sum(r > 0 for r in seq),
                   "hit_at_5": sum(r > 0 for r in seq) / len(seq),
                   "mrr_at_5": sum(1 / r for r in seq if r) / len(seq),
                   "rank_sha256": hashlib.sha256(bytes(seq)).hexdigest()}
            for name, seq in ranks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing official MultiDoc2Dial ZIP")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit-dialogues", type=int, help="Use the first N dialogues for a smoke test")
    args = parser.parse_args()
    if args.limit_dialogues is not None and args.limit_dialogues < 1:
        parser.error("--limit-dialogues must be positive")
    path = args.archive or ensure_archive()
    if args.archive:
        verify_archive(path)
    bm25, dialogues = load_archive(path, args.split)
    result = evaluate(bm25, dialogues[:args.limit_dialogues])
    print(json.dumps(result, indent=2))
    if args.split == "test" and args.limit_dialogues is None:
        expected = json.loads(Path(__file__).with_name("test_ranks.json").read_text(encoding="utf-8"))
        if {k: v["rank_sha256"] for k, v in result.items()} != expected:
            raise SystemExit("Official test rank sequences differ from the frozen reference.")


if __name__ == "__main__":
    main()
