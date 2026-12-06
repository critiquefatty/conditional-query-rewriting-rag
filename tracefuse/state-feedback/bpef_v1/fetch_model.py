"""Fetch the pinned reader checkpoint and verify the recorded Git/LFS digests."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


HERE = Path(__file__).resolve().parent
REPO = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SUFFIXES = (".safetensors", ".json", ".txt", ".jinja")


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Unexpected checkpoint file size: {path.name}")
    if "lfs" in entry:
        digest = hashlib.sha256()
        expected = entry["lfs"]["oid"]
    else:
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode("ascii"))
        expected = entry["oid"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint file checksum: {path.name}")


def main():
    manifest = json.loads((HERE / "model_manifest.json").read_bytes())
    files = [entry for entry in manifest if entry["path"].endswith(SUFFIXES)]
    output = HERE / "verified_model"
    marker = output / "VERIFIED"
    marker.unlink(missing_ok=True)
    snapshot_download(
        repo_id=REPO, revision=REVISION, local_dir=output,
        allow_patterns=[entry["path"] for entry in files],
    )
    for entry in files:
        verify(output / entry["path"], entry)
    marker.write_text(REVISION, encoding="ascii")


if __name__ == "__main__":
    main()
