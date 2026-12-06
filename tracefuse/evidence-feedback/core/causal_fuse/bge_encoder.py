"""Pinned CPU encoding for the official-test hybrid profile."""
from pathlib import Path
from time import perf_counter
import hashlib

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
HASHES = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    def __init__(self, model_dir: Path, threads=8):
        for name, expected in HASHES.items():
            with (model_dir / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected bytes for {name} at {model_dir}")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / "onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = [node.name for node in self.session.get_inputs()]
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.tokenizer.enable_padding(pad_id=self.pad_id)

    def encode(self, texts, max_length, batch_size, label=None):
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        lengths = np.array([len(x.ids) for x in self.tokenizer.encode_batch(texts)])
        order = np.argsort(np.minimum(lengths, max_length), kind="stable")
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=self.pad_id)
        embeddings = np.empty((len(texts), 384), dtype=np.float32)
        started = perf_counter()
        for offset in range(0, len(order), batch_size):
            positions = order[offset:offset + batch_size]
            encodings = self.tokenizer.encode_batch([texts[i] for i in positions])
            feed = {"input_ids": np.asarray([x.ids for x in encodings], dtype=np.int64),
                    "attention_mask": np.asarray([x.attention_mask for x in encodings], dtype=np.int64),
                    "token_type_ids": np.asarray([x.type_ids for x in encodings], dtype=np.int64)}
            hidden, *_ = self.session.run(None, {name: feed[name] for name in self.inputs})
            cls = hidden[:, 0, :]
            embeddings[positions] = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            if label and ((offset // batch_size + 1) % 16 == 0 or offset + batch_size >= len(order)):
                print(f"{label}: {min(len(order), offset + batch_size)}/{len(order)} in "
                      f"{perf_counter() - started:.1f}s", flush=True)
        return embeddings, int(np.count_nonzero(lengths > max_length))
