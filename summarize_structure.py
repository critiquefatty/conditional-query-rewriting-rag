"""Build report snapshots from saved experiment rankings."""
from collections import Counter
import json

from benchmark import OUTPUT_DIR, atomic_text, score
from compare_chunking import METHODS, load_indexes, read_rows, turn_key
from experiment2 import CELLS, hit5_effect, summarize


STRUCTURE = OUTPUT_DIR / "structure"
CASES = (
    ("dmv", "b515792cb5c12eaf734c1ec5ec15023f", 7),
    ("dmv", "71f2c56d6ef73a9d56b9bcb7f95cd8f6", 15),
)


def save(filename, data):
    atomic_text(STRUCTURE / filename, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def test_breakdown():
    baseline = {turn_key(row): row for row in read_rows(OUTPUT_DIR / "test_turns.jsonl")}
    rows = read_rows(STRUCTURE / "test_turns.jsonl")
    assert {turn_key(row) for row in rows} == baseline.keys() and len(rows) == 4335
    for row in rows:
        saved = baseline[turn_key(row)]
        for method, arm in row["methods"].items():
            source = saved["methods"][row["route"] if method == "conditional" else method]
            assert arm["query"] == source["query"] and arm["word_rank"] == source["rank"]
            arm["rank"] = arm["structure_rank"]
            arm["history_tokens"] = source["history_tokens"]
    groups = {"all": rows}
    for stratum in ("first", "continued", "switched"):
        groups[stratum] = [row for row in rows if row["stratum"] == stratum]
    results = {}
    for name, group in groups.items():
        paired_outcomes = Counter(
            (row["methods"]["conditional"]["rank"] is not None,
             row["methods"]["recent2"]["rank"] is not None)
            for row in group
        )
        results[name] = {
            **summarize(group, METHODS),
            "conditional_rewrite_rate": sum(row["route"] == "recent2" for row in group) / len(group),
            "recent2_rewrite_rate": sum(bool(baseline[turn_key(row)]["methods"]["recent2"]["history_turns"])
                                        for row in group) / len(group),
            "conditional_only_hits": paired_outcomes[True, False],
            "recent2_only_hits": paired_outcomes[False, True],
            "conditional_minus_recent2_hit5": hit5_effect(group, {"conditional": 1, "recent2": -1}),
        }
    original = json.loads((STRUCTURE / "test_summary.json").read_text())
    for method, values in original["structure"].items():
        for metric, val in values.items():
            assert abs(results["all"]["methods"][method][metric] - val) < 1e-10
    save("test_breakdown.json", {"turns": len(rows), "groups": results})

    by_turn = {turn_key(row): row for row in rows}
    cases = []
    for key in CASES:
        row, source = by_turn[key], baseline[key]
        cases.append({
            "domain": key[0], "dialogue_id": key[1], "turn_id": key[2],
            "question": source["question"], "reference_answer": source["reference_answer"],
            "gold_refs": source["gold_refs"], "stratum": row["stratum"], "route": row["route"],
            "methods": {name: row["methods"][name] for name in ("current", "recent2", "conditional")},
        })
    assert cases[0]["methods"]["conditional"]["rank"] == 1 and cases[0]["methods"]["recent2"]["rank"] is None
    assert cases[1]["methods"]["conditional"]["rank"] is None and cases[1]["methods"]["recent2"]["rank"] == 1
    save("case_provenance.json", cases)


def history_ablation():
    source_dir = OUTPUT_DIR / "experiment2"
    rows = read_rows(source_dir / "ablation_turns.jsonl")
    baseline = {turn_key(row): row for row in read_rows(OUTPUT_DIR / "validation_turns.jsonl")}
    official = {turn_key(row): row for row in read_rows(STRUCTURE / "validation_turns.jsonl")}
    word_index, structure_index = load_indexes()
    assert len(rows) == 790 and len({turn_key(row)[:2] for row in rows}) == 120
    for row in rows:
        key = turn_key(row)
        gold = {(ref["doc_id"], ref["span_id"]) for ref in baseline[key]["gold_refs"]}
        rankings = {}
        for arm in row["methods"].values():
            query = arm["query"]
            if query not in rankings:
                rankings[query] = word_index.search(query), structure_index.search(query)
            old, structured = rankings[query]
            assert [passage["id"] for passage, _ in old] == arm["hits"]
            assert score(old, row["domain"], gold) == arm["rank"]
            arm["rank"] = score(structured, row["domain"], gold)
        assert row["methods"]["recent_full"]["rank"] == official[key]["methods"]["recent2"]["structure_rank"]
    groups = {
        "all": {
            **summarize(rows, CELLS),
            "paired_hit5_effects": {
                "main_effect_selection": hit5_effect(rows, dict(zip(CELLS, (-0.5, -0.5, 0.5, 0.5)))),
                "main_effect_compression": hit5_effect(rows, dict(zip(CELLS, (-0.5, 0.5, -0.5, 0.5)))),
            },
        },
    }
    save("ablation_summary.json", {"groups": groups})


if __name__ == "__main__":
    test_breakdown()
    history_ablation()
