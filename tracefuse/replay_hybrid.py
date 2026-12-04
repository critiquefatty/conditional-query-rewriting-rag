"""Replay official-test retrieval-only hybrid inference from verified BGE vectors or weights."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


QUERY_HASH = "fa8f16910f04f3a802b5f490de37e969ecf1c7c439591a463b6d30766dc006d0"


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Scores:
    def __init__(self, passages, query_vectors, keys):
        self.passages = passages
        self.rows = {key: i for i, key in enumerate(keys)}
        self.cosine = query_vectors @ passages.T
        np.clip(self.cosine, -1, 1, out=self.cosine)

    def raw(self, text):
        return self.cosine[self.rows[text_key(text)]]


def checked_array(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected embedding cache {path}")
    return np.load(path, allow_pickle=False)


def build_scores(args, bm25, dialogues):
    texts = list(dict.fromkeys(t["text"] for d in dialogues for t in d["turns"] if t["role"] == "user"))
    keys = [text_key(text) for text in texts]
    if args.model_dir:
        from bge_encoder import Encoder, PREFIX
        encoder = Encoder(args.model_dir)
        corpus = [p["title"] + "\n" + p["text"] for p in bm25.passages]
        passages, _ = encoder.encode(corpus, 256, 16, "passages")
        queries, _ = encoder.encode([PREFIX + t for t in texts], 256, 16, "questions")
    else:
        passages = checked_array(args.passage_cache, "ab7f6a0c1e8ff93c1440aaa1fc7ed4662425ec45802dd4416edcaf0e5020889d")
        with checked_array(args.query_cache, QUERY_HASH) as data:
            lookup = {key: i for i, key in enumerate(data["text_sha256"])}
            queries = data["embeddings"][[lookup[key] for key in keys]]
    return Scores(passages, queries, keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Root of the contributed BM25 checkout")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--passage-cache", type=Path)
    parser.add_argument("--query-cache", type=Path)
    parser.add_argument("--limit-dialogues", type=int)
    args = parser.parse_args()
    if bool(args.model_dir) == bool(args.passage_cache or args.query_cache):
        parser.error("Choose a model directory or a pair of frozen embedding caches")
    if not args.model_dir and not (args.passage_cache and args.query_cache):
        parser.error("Both embedding caches are required")
    if args.limit_dialogues is not None and args.limit_dialogues < 1:
        parser.error("Use a positive dialogue limit")
    sys.path.insert(0, str(args.repo.resolve()))
    from benchmark import score, scored_turns
    from history_bm25.evaluate import load_archive
    from history_bm25.model import BCARScale, ScaleIndex, top_k
    from multidoc_data import verify_archive
    from dense_model import DenseConfig, DenseIndex, DenseV42

    verify_archive(args.archive)
    bm25, dialogues = load_archive(args.archive, "test")
    dialogues = dialogues[:args.limit_dialogues]
    lexical = ScaleIndex(bm25)
    semantic = DenseIndex(lexical, build_scores(args, bm25, dialogues))
    profiles = json.loads((args.repo / "history_bm25/profiles.json").read_bytes())
    config = DenseConfig(beta_cos=28., theta0=-4., w_out=36., w_in=5., rho=.97)
    ranks = []
    for dialogue in dialogues:
        sparse_state = BCARScale.from_profile(lexical, profiles["retrieved"])
        dense_state = DenseV42(semantic, config)
        by_turn = {}
        for turn in dialogue["turns"]:
            if turn["role"] == "user":
                q = turn["text"]
                sparse = sparse_state.retrieve(q)
                dense = dense_state.retrieve(q)
                ranking = top_k(.35 * sparse.probability + .65 * dense.probability, positive=True)
                by_turn[turn["turn_id"]] = [(bm25.passages[pos], 0) for pos in ranking]
                sparse_state.observe_retrieved(sparse, "posterior_top5")
                dense_state.observe_retrieved(dense, dense.rank())
        for turn, _, reply, _ in scored_turns(dialogue):
            refs = {(r["doc_id"], r["span_id"]) for r in reply["refs"]}
            ranks.append(score(by_turn[turn["turn_id"]], dialogue["domain"], refs) or 0)
    with gzip.open(Path(__file__).with_name("turn_ranks.csv.gz"), "rt") as stream:
        expected = [int(r["hybrid_self"]) for r in csv.DictReader(stream) if r["split"] == "test"]
    n = len(ranks)
    mismatches = sum(r != ref for r, ref in zip(ranks, expected))
    if (args.limit_dialogues is None and n != len(expected)) or n > len(expected):
        raise ValueError("Unexpected number of scored turns")
    print(f"{n} turns; Hit@5 {100*sum(bool(r) for r in ranks)/n:.2f}%; {mismatches} rank differences")
    if mismatches:
        raise SystemExit("Rank sequence differs from the frozen record")


if __name__ == "__main__":
    main()
