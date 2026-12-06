"""Locate the common retrieval code and locally installed inference models."""
import os
from pathlib import Path
import sys


def project_root():
    configured = os.environ.get("TRACEFUSE_PROJECT")
    roots = [Path(configured)] if configured else [Path(__file__).resolve().parents[1], Path("/arrayb/liuhuayi/RAG")]
    for root in roots:
        if (root / "multidoc_eval.py").is_file():
            return root
    raise FileNotFoundError("Set TRACEFUSE_PROJECT to the checkout containing multidoc_eval.py")


def retrieval_paths():
    project = str(project_root())
    if project not in sys.path:
        sys.path.append(project)
    extra = os.environ.get("TRACEFUSE_ONNX_DEPS", "/home/ext8/liuhuayi/rag_wave5/work_a/deps")
    if Path(extra).is_dir() and extra not in sys.path:
        sys.path.append(extra)


def small_encoder(root):
    return Path(os.environ.get("TRACEFUSE_BGE_SMALL", str(root / "bge_small")))
