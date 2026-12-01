"""Inspect the blind review packet and record one reviewer's adjudications."""
import argparse
import json
from pathlib import Path
import sys

from benchmark import atomic_text
from test_experiments import CODES, DEST, MISSING, read_json


ACCURACY = dict(zip("cpiae", ("correct", "partial", "incorrect", "abstain", "generation_error")))
CITATION = dict(zip("spun", ("supported", "partial", "unsupported", "none")))
ABSTENTION = dict(zip("ju-", ("justified", "unnecessary", "na")))


def cases():
    return read_json(DEST / "answers_blinded.json")["cases"]


def cited(response):
    if not response["sources"]:
        return None
    ident = response["sources"][0]["id"]
    return next(x for x in response["visible_passages"] if x["id"] == ident)


def display(start, end, full_history):
    for row in cases()[start - 1:end]:
        print(f"\n{row['id']} {row['domain']} {row['stratum']}: {row['question']}")
        for item in (row["history"] if full_history else row["history"][-2:]):
            print("Prior:", item["question"], "|", item["answer"])
        print("Reference:", row["reference_answer"])
        print("Gold:", " | ".join(g["text"] for g in row["gold"]))
        groups = {}
        for label, response in row["answers"].items():
            evidence = cited(response)
            key = (response["answer"], str(evidence), response.get("error"),
                   tuple(p["id"] for p in response["visible_passages"]) if response["answer"] == MISSING else ())
            if key in groups:
                groups[key][0] += label
            else:
                groups[key] = [label, response, evidence]
        for labels, response, evidence in groups.values():
            if response.get("error"):
                print(labels, "ERROR", response["error"])
                continue
            print(labels, response["answer"])
            if evidence:
                print("Cited:", evidence["title"], "/", " ".join(evidence["text"].split()))
            elif response["answer"] == MISSING:
                for p in response["visible_passages"]:
                    print("Available:", p["title"], "/", " ".join(p["text"].split()))


def record(target):
    packet = {r["id"]: r["answers"] for r in cases()}
    ratings = read_json(target) if target.exists() else {}
    for line in sys.stdin:
        if not line.strip():
            continue
        ident, labels, accuracy, citation, abstention, reason = line.strip().split(maxsplit=5)
        grade = {"accuracy": ACCURACY[accuracy], "citation": CITATION[citation],
                 "abstention": ABSTENTION[abstention], "reason": reason}
        row = ratings.setdefault(ident, {})
        for label in labels:
            assert label in CODES
            answer = packet[ident][label]
            assert (answer["answer"] == MISSING) == (accuracy == "a"), (ident, label, "abstain")
            assert bool(answer.get("error")) == (accuracy == "e"), (ident, label, "error")
            assert bool(answer["sources"]) == (citation != "n"), (ident, label, "source")
            assert (abstention != "-") == (accuracy == "a"), (ident, label, "abstention")
            if label in row and row[label] != grade:
                raise ValueError((ident, label, "rating already exists"))
            row[label] = grade
    atomic_text(target,json.dumps(ratings,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print("Recorded",sum(len(row) for row in ratings.values()),"of 192 ratings")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    listing=subs.add_parser("show")
    listing.add_argument("start",type=int)
    listing.add_argument("end",type=int)
    listing.add_argument("--full-history",action="store_true")
    grades=subs.add_parser("record")
    grades.add_argument("--output",type=Path,default=DEST/"ratings_ai.json")
    args=parser.parse_args()
    if args.mode=="show":
        display(args.start,args.end,args.full_history)
    else:
        record(args.output)
