"""Cross the feedback modes of the released lexical and dense retrievers."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from frozen_inputs import HeldOutCosines, dense, load_splits, query_embeddings, verify_inputs, write_json
from frozen_retrieval import SpanScorer
from v4.data import human_streams, user_streams

MODES = ("none", "retrieval", "answer")


def predictions(corpus, rows, lexical, semantic, protocol, freeze, matched):
    wanted = {r["key"] for r in rows}
    outputs = {}
    for mode in MODES:
        profile = "system" if matched or mode == "retrieval" else "human"
        config = dense.DenseConfig(**freeze["dense"][profile])
        if mode == "none":
            bm25 = dense.BCARScale.from_profile(lexical, protocol[f"{profile}_profile"])
            bge = dense.DenseV42(semantic, config)
            sparse = ((r["key"], p, p.rank()) for r in rows for p in [bm25.retrieve(r["q"])])
            semantic_predictions = ((r["key"], p, p.rank()) for r in rows for p in [bge.retrieve(r["q"])])
        elif mode == "answer":
            sparse = dense.bm25_stream(lexical, human_streams(corpus), protocol[f"{profile}_profile"], True)
            semantic_predictions = dense.dense_pass(semantic, config, dense.dense_human_streams(rows, corpus), True)
        else:
            sparse = dense.bm25_stream(lexical, user_streams(corpus), protocol["system_profile"], False)
            semantic_predictions = dense.dense_pass(semantic, config, user_streams(corpus), False)
        for channel, stream in (("bm25", sparse), ("bge", semantic_predictions)):
            output = {key: (prediction.probability.copy(), ranking.copy())
                      for key, prediction, ranking in stream if key in wanted}
            if output.keys() != wanted:
                raise ValueError(f"Incomplete {channel} {mode} predictions")
            outputs[channel, mode] = output
        print(f"Cached {mode} predictions", flush=True)
    return outputs


def summarize(ranks):
    count = len(ranks)
    return {
        "turns": count,
        "hit1": 100 * sum(rank == 1 for rank in ranks) / count,
        "hit5": 100 * sum(rank > 0 for rank in ranks) / count,
        "mrr5": 100 * sum(1 / rank for rank in ranks if rank) / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--matched", action="store_true", help="Hold both retrieval-feedback profiles fixed")
    args = parser.parse_args()
    history, structure, protocol, freeze, _, _, manifest, _ = verify_inputs()
    splits = load_splits(structure)
    keys, vectors, _ = query_embeddings(splits, manifest, create=False)
    lexical = dense.ScaleIndex(history)
    semantic = dense.DenseIndex(history, HeldOutCosines(keys, vectors))
    scorer = SpanScorer(history.passages)
    rows, corpus, _ = splits["test"]
    outputs = predictions(corpus, rows, lexical, semantic, protocol, freeze, args.matched)
    results = {}
    for bm25, bge in product((*MODES, "off"), repeat=2):
        if bm25 == bge == "off":
            continue
        weights = (0.5, 0.65) if bm25 == bge == "retrieval" else (0.5,)
        for alpha in weights:
            ranks = []
            for row in rows:
                key = row["key"]
                if bm25 == "off":
                    ranking = outputs["bge", bge][key][1]
                elif bge == "off":
                    ranking = outputs["bm25", bm25][key][1]
                else:
                    scores = dense.mixture(outputs["bm25", bm25][key][0], outputs["bge", bge][key][0], alpha)
                    ranking = dense.top_k(scores, positive=True)
                ranks.append(scorer(row, ranking))
            label = f"{bm25}/{bge}/{alpha:.2f}"
            results[label] = {"overall": summarize(ranks), "ranks": ranks,
                              **{group: summarize([rank for row, rank in zip(rows, ranks) if row["group"] == group])
                                 for group in ("first", "continued", "switched")}}
            print(label, results[label]["overall"], flush=True)
    expected_scores = {"none/off/0.50": 41.01, "retrieval/off/0.50": 60.30,
                       "retrieval/retrieval/0.65": 65.33}
    if not args.matched:
        expected_scores.update({"answer/off/0.50": 68.97, "answer/answer/0.50": 72.90})
    for label, expected in expected_scores.items():
        assert round(results[label]["overall"]["hit5"], 2) == expected, label
    write_json(args.out, {"keys": [row["key"] for row in rows], "matched_profiles": args.matched, "results": results})


if __name__ == "__main__":
    main()
