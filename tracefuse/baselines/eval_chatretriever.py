"""Evaluate the released ChatRetriever adapter on the shared corpus."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_disco import evaluate, evaluation_input

SUFFIX = "<|extra_0|><|extra_1|><|extra_2|>"


def message(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>"


def query_text(tokenizer, question, history):
    turns = [
        [message("user", exchange["question"])] +
        ([message("assistant", exchange["answer"])] if exchange["answer"] else [])
        for exchange in history
    ]
    budget = 994 - len(tokenizer.encode(question))
    lengths = [len(tokenizer.encode(exchange["question"])) +
               len(tokenizer.encode(exchange["answer"])) for exchange in history]
    first = 0
    remaining = sum(lengths)
    while remaining > budget and first < len(turns):
        remaining -= lengths[first]
        first += 1
    parts = [text for pair in turns[first:] for text in pair]
    parts.append(message("user", question))
    return "\n".join(parts)


def encoder(model, tokenizer, texts, length, batch_size):
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            ids = [tokenizer.encode(text, add_special_tokens=False)[:length-len(suffix)] + suffix
                   for text in texts[start:start+batch_size]]
            inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
            hidden = model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            positions = inputs.attention_mask.sum(dim=1) - 1
            yield torch.nn.functional.normalize(
                hidden[torch.arange(len(ids), device=positions.device), positions].float(),
                dim=-1,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, local_files_only=True)
    tokenizer.pad_token = "<|extra_3|>"
    tokenizer.padding_side = "right"
    passages, rows, queries = evaluation_input(lambda q, h: query_text(tokenizer, q, h))
    base = AutoModelForCausalLM.from_pretrained(
        args.base, trust_remote_code=True, local_files_only=True, use_flash_attn=False,
        torch_dtype=torch.bfloat16, bf16=True, device_map={"": 0},
    )
    base = PeftModel.from_pretrained(base, args.adapter, local_files_only=True).merge_and_unload()
    model = base.transformer.eval()
    del base
    print("Encoding the shared document collection", flush=True)
    docs = torch.cat(list(encoder(model, tokenizer, [message("assistant", p["text"]) for p in passages], 384, 4)))
    print("Ranking official test turns", flush=True)
    metadata = {"base": json.loads((args.base / "provenance.json").read_text()),
                "adapter": json.loads((args.adapter / "provenance.json").read_text())}
    evaluate(passages, rows, docs, encoder(model, tokenizer, queries, 1024, 4), metadata, args.out)


if __name__ == "__main__":
    main()
