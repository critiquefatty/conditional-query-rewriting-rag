"""Compare the official MultiDoc2Dial structure index with the word-budget index."""

import argparse
import json
import random
from collections import Counter, defaultdict
from zipfile import ZipFile

from analyze_benchmark import percentile, raw_targets
from benchmark import METHOD_IDS, OUTPUT_DIR, atomic_text, compact, score
from multidoc_data import ARCHIVE_SHA256, ensure_archive, passages_for_document
from multidoc_eval import BM25


UPSTREAM = (
    "https://github.com/wyu-du/multidoc2dial/blob/"
    "ceb4eaaabf784a8a4a916e912776b1d030804bb4/scripts/data_preprocessor.py#L26-L64"
)
METHODS = (*METHOD_IDS, "conditional")
EXPECTED_TURNS = {"validation": 4427, "test": 4335}


def structure_groups(spans):
    """Use the released D_struct rule and the archive's original span order."""
    group = []
    for span in spans:
        if group:
            previous = group[-1]
            if (span["id_sec"] != previous["id_sec"]
                    and span["title"].strip() != previous["title"].strip()):
                yield group
                group = []
        group.append(span)
    if group:
        yield group


def structure_passages(domain, document):
    for number, spans in enumerate(structure_groups(document["spans"].values()), start=1):
        # The upstream passage uses the title path of the final span in a group.
        parents = spans[-1]["parent_titles"]
        titles = [parent["text"] for parent in parents] if len(parents) > 1 else [document["title"]]
        heading = " / ".join(title.replace("/", "-").partition("#")[0] for title in titles)
        body = " ".join(span["text_sp"] for span in spans)
        content = f"{heading} // {body}".translate(str.maketrans("\n\r\t", "   ")).strip()
        yield {
            "id": f"{domain}/{document['doc_id']}/{number}",
            "domain": domain,
            "doc_id": document["doc_id"],
            "title": document["title"],
            "text": content,
            "span_ids": [str(span["id_sp"]) for span in spans],
        }


def load_indexes():
    with ZipFile(ensure_archive()) as archive:
        with archive.open("multidoc2dial/multidoc2dial_doc.json") as source:
            documents = json.load(source)["doc_data"]
    word_chunks, structure = [], []
    for domain, docs in documents.items():
        for document in docs.values():
            word_chunks.extend(passages_for_document(domain, document))
            structure.extend(structure_passages(domain, document))
    expected_structure_counts = {"dmv": 1562, "ssa": 591, "studentaid": 783, "va": 1174}
    if len(word_chunks) != 4608 or Counter(p["domain"] for p in structure) != expected_structure_counts:
        raise ValueError("Unexpected passage counts for the pinned corpus")
    for passages in (word_chunks, structure):
        if len({p["id"] for p in passages}) != len(passages):
            raise ValueError("Duplicate passage IDs")
    word_spans, structural_spans = (
        Counter((p["domain"], p["doc_id"], span) for p in passages for span in p["span_ids"])
        for passages in (word_chunks, structure)
    )
    if word_spans != structural_spans:
        raise ValueError("Passage indexes cover different source spans")
    return BM25(word_chunks), BM25(structure)


def turn_key(row):
    return row["domain"], row["dialogue_id"], row["turn_id"]


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def replay(split, routed_dir, word_index, structure_index):
    baseline = read_rows(OUTPUT_DIR / f"{split}_turns.jsonl")
    routed = read_rows(routed_dir / "conditional_turns.jsonl")
    by_turn = {turn_key(row): row for row in routed}
    targets = raw_targets(split)
    if not len(baseline) == len(routed) == len(by_turn) == len(targets) == EXPECTED_TURNS[split]:
        raise ValueError(f"Incomplete {split} inputs")
    for row in baseline:
        key = turn_key(row)
        _, question, _, _, gold, stratum = targets.pop(key)
        routed_row = by_turn.pop(key)
        refs = {(ref["doc_id"], ref["span_id"]) for ref in row["gold_refs"]}
        if refs != gold or row["question"] != question or row["stratum"] != stratum:
            raise ValueError(f"Scoring annotations differ at {key}")
        methods = row["methods"]
        conditional = routed_row["methods"]["conditional"]
        if methods[routed_row["route"]] != conditional:
            raise ValueError(f"Conditional routing differs at {key}")
        arms = {}
        rankings = {}
        for method, previous in {**methods, "conditional": conditional}.items():
            query = previous["query"]
            if query not in rankings:
                rankings[query] = word_index.search(query), structure_index.search(query)
            old, new = rankings[query]
            if [p["id"] for p, _ in old] != previous["hits"] or score(old, key[0], gold) != previous["rank"]:
                raise ValueError(f"Saved ranking differs at {key}, {method}")
            arms[method] = {
                "query": query,
                "word_rank": previous["rank"],
                "structure_rank": score(new, key[0], gold),
                "structure_hits": [p["id"] for p, _ in new],
            }
        yield {"domain": key[0], "dialogue_id": key[1], "turn_id": key[2], "stratum": stratum,
               "route": routed_row["route"], "methods": arms}


def metrics(rows, rank_field):
    results = {}
    for method in METHODS:
        ranks = [row["methods"][method][rank_field] for row in rows]
        results[method] = {
            "hit1": ranks.count(1) / len(rows),
            "hit5": (len(rows) - ranks.count(None)) / len(rows),
            "mrr5": sum(1 / rank for rank in ranks if rank) / len(rows),
        }
    return results


def hit5_comparison(rows):
    changes = defaultdict(Counter)
    for row in rows:
        totals = changes[(row["domain"], row["dialogue_id"])]
        totals["turns"] += 1
        for method, arm in row["methods"].items():
            totals[method] += int(arm["structure_rank"] is not None) - int(arm["word_rank"] is not None)
    dialogues = [(totals["turns"], *(totals[m] for m in METHODS)) for totals in changes.values()]
    rng = random.Random(20261130)
    samples = {method: [] for method in METHODS}
    for _ in range(3000):
        turns, *deltas = map(sum, zip(*rng.choices(dialogues, k=len(dialogues))))
        for method, delta in zip(METHODS, deltas):
            samples[method].append(delta / turns)
    return {
        method: {
            "difference": sum(totals[method] for totals in changes.values()) / len(rows),
            "ci95": [percentile(samples[method], p) for p in (0.025, 0.975)],
        }
        for method in METHODS
    }


def main(split):
    saved = json.loads((OUTPUT_DIR / f"{split}_summary.json").read_text(encoding="utf-8"))
    routed_dir = OUTPUT_DIR / ("experiment2" if split == "validation" else "held_out")
    routed_summary = "conditional_summary.json" if split == "validation" else "retrieval_summary.json"
    routed = json.loads((routed_dir / routed_summary).read_text(encoding="utf-8"))
    if saved["archive_sha256"] != ARCHIVE_SHA256 or saved["model"] != routed["model"]:
        raise ValueError(f"The {split} runs use different archives or models")
    word_index, structure_index = load_indexes()
    rows = list(replay(split, routed_dir, word_index, structure_index))
    summary = {
        "split": split,
        "model": saved["model"],
        "archive_sha256": ARCHIVE_SHA256,
        "structure_source": UPSTREAM,
        "dialogues": len({turn_key(row)[:2] for row in rows}),
        "turns": len(rows),
        "word_passages": len(word_index.passages),
        "structure_passages": len(structure_index.passages),
        "word": metrics(rows, "word_rank"),
        "structure": metrics(rows, "structure_rank"),
        "hit5_structure_minus_word": hit5_comparison(rows),
        "bootstrap": {"unit": "dialogue", "replicates": 3000, "seed": 20261130},
    }
    dest = OUTPUT_DIR / "structure"
    dest.mkdir(exist_ok=True)
    atomic_text(dest / f"{split}_turns.jsonl", "".join(compact(row) + "\n" for row in rows))
    atomic_text(dest / f"{split}_summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=EXPECTED_TURNS, default="validation")
    main(parser.parse_args().split)
