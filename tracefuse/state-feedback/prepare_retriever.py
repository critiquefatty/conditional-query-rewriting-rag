"""Restore the retriever source snapshot from the pinned upstream Git tree."""

import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
REVISION = "39e553c6ffd8675ec335e6e24348dec0dbf5cc6f"
FROZEN = Path("independent_probes_v1/retriever")
FILES = (
    "demo.py", "rag_core.py", "multidoc_eval.py",
    "history_bm25/__init__.py", "history_bm25/model.py", "history_bm25/profiles.json",
    "tracefuse/dense_model.py", "tracefuse/replay_hybrid.py",
)


def main():
    record = json.loads((ROOT / "results/v2/stage2_decision.json").read_text(encoding="utf-8"))
    hashes = record["frozen_sha256"]
    for name in FILES:
        path = FROZEN / name
        data = subprocess.check_output(["git", "-C", str(REPO), "show", f"{REVISION}:{name}"])
        # The experiment snapshot came from a Windows checkout.
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        expected = hashes.get(path.as_posix())
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Frozen retriever checksum mismatch: {path}")
        target = ROOT / path
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Existing retriever file differs from the snapshot: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(f"Frozen retriever ready under {FROZEN}")


if __name__ == "__main__":
    main()
