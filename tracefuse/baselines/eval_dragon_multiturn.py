"""Evaluate NVIDIA's released DRAGON-Multiturn retriever."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from eval_disco import evaluate, evaluation_input


def format_query(question, history):
    parts = []
    for exchange in history:
        parts.append(f"user: {exchange['question']}")
        if exchange["answer"]:
            parts.append(f"agent: {exchange['answer']}")
    parts.append(f"user: {question}")
    return "\n".join(parts)


def encode(path, tokenizer, texts, batch_size):
    model = AutoModel.from_pretrained(path, local_files_only=True).eval().cuda()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start+batch_size], truncation=True, max_length=512,
                               padding=True, return_tensors="pt").to("cuda")
            yield model(**inputs).last_hidden_state[:, 0, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    passages, rows, texts = evaluation_input(format_query)
    tokenizer = AutoTokenizer.from_pretrained(args.query, local_files_only=True)
    print("Encoding the shared document collection", flush=True)
    documents = torch.cat(list(encode(args.document, tokenizer, [p["text"] for p in passages], 16)))
    tokenizer.truncation_side = "left"
    print("Ranking official test turns", flush=True)
    metadata = {name: json.loads((path / "provenance.json").read_text())
                for name, path in (("query", args.query), ("document", args.document))}
    evaluate(passages, rows, documents, encode(args.query, tokenizer, texts, 16), metadata, args.out)


if __name__ == "__main__":
    main()
