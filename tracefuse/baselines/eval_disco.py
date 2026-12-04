"""Evaluate released DiSCo checkpoints on the paper's MultiDoc2Dial corpus."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from benchmark import atomic_text, score, scored_turns
from compare_chunking import load_indexes
from history_benchmark_data import dialogues, digest


def encode(path, texts, batch_size):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(path, local_files_only=True).eval().cuda()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start + batch_size], truncation=True,
                               max_length=256, padding=True, return_tensors="pt").to("cuda")
            activations = model(**tokens).logits.relu().log1p()
            yield (activations * tokens.attention_mask.unsqueeze(-1)).amax(dim=1)


def evaluation_input(format_query):
    _, index = load_indexes()
    passages = index.passages
    corpus = dialogues("test")
    rows, texts = [], []
    for dialogue in corpus:
        for turn, history, reply, _ in scored_turns(dialogue):
            key = dialogue["domain"], dialogue["id"], turn["turn_id"]
            refs = {(ref["doc_id"], ref["span_id"]) for ref in reply["refs"]}
            rows.append((key, refs))
            texts.append(format_query(turn["text"], history))
    assert (len(passages), len(corpus), len(rows)) == (4110, 661, 4335)
    verification = Path("data/benchmark/history_retrieval/test_verification.json")
    assert digest([key for key, _ in rows]) == json.loads(verification.read_text())["dataset_turn_hash"]
    return passages, rows, texts


def evaluate(passages, rows, documents, queries, metadata, out):
    rankings = []
    for block in queries:
        scores = block @ documents.T
        order = torch.argsort(scores, descending=True, stable=True)[:, :5].cpu().tolist()
        for indices in order:
            key, refs = rows[len(rankings)]
            rank = score([(passages[i], None) for i in indices], key[0], refs)
            rankings.append({"key": key, "rank": rank, "top5": [passages[i]["id"] for i in indices]})
        if len(rankings) % 512 == 0:
            print(f"{len(rankings)}/{len(rows)}", flush=True)
    assert len(rankings) == len(rows)
    ranks = [row["rank"] for row in rankings]
    info = {
        **metadata,
        "turn_hash": digest([key for key, _ in rows]),
        "passage_hash": digest([p["id"] for p in passages]),
        "metrics": {
            "Hit@1": 100 * sum(rank == 1 for rank in ranks) / len(ranks),
            "Hit@5": 100 * sum(rank is not None for rank in ranks) / len(ranks),
            "MRR@5": 100 * sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        },
        "rows": rankings,
    }
    atomic_text(out, json.dumps(info))
    print(info["metrics"], flush=True)


def format_disco(question, history):
    parts = [question]
    for exchange in reversed(history):
        parts.extend(exchange[field] for field in ("answer", "question") if exchange[field])
    return " [SEP] ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    passages, rows, texts = evaluation_input(format_disco)
    print("Encoding the shared document collection", flush=True)
    documents = torch.cat(list(encode(args.document, [p["text"] for p in passages], 12)))
    print("Ranking official test turns", flush=True)
    metadata = {name: json.loads((path / "provenance.json").read_text())
                for name, path in (("query", args.query), ("document", args.document))}
    evaluate(passages, rows, documents, encode(args.query, texts, 8), metadata, args.out)


if __name__ == "__main__":
    main()
