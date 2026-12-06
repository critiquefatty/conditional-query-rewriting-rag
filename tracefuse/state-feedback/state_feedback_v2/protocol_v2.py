"""Frozen public protocol and read-only artifact paths."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / "independent_probes_v1"
SCREEN = ROOT / "state_feedback_screen"
MODEL = ROOT / "bpef_v1/verified_model"
PANELS = FROZEN / "panels.json"
ARMS = ("v2_arm0_base", "v2_arm1_prob_only", "v2_arm2_repr_only",
        "v2_arm3_dual_joint", "v2_arm4_dual_fast")
SIZES = {"dev": (64, 444, 438), "E": (100, 679, 659)}
BATCH_EPISODES = 12
MAX_NEW = 80

# Lex JSON without deserializing annotation values. Only key/question may exit.
JSON_TOKEN = re.compile(r'\s*("(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^{}\[\]:,"\s]+)')


def public_rows(split):
    if split not in SIZES:
        raise ValueError(split)
    with PANELS.open(encoding="utf8") as stream:
        source = stream.read()
    tokens = (match[1] for match in JSON_TOKEN.finditer(source))

    def skip(first):
        depth = int(first in ("{", "["))
        while depth:
            token = next(tokens)
            depth += (token in ("{", "[")) - (token in ("}", "]"))

    assert next(tokens) == "{"
    for name in tokens:
        assert next(tokens) == ":"
        first = next(tokens)
        if json.loads(name) == split:
            assert first == "["
            break
        skip(first)
        assert next(tokens) == ","
    else:
        raise ValueError(split)

    for first in tokens:
        if first == "]":
            return
        assert first == "{"
        row = {}
        for field in tokens:
            assert next(tokens) == ":"
            first = next(tokens)
            if field == '"key"':
                assert first == "["
                key = [json.loads(next(tokens))]
                separator = next(tokens)
                while separator == ",":
                    key.append(json.loads(next(tokens)))
                    separator = next(tokens)
                assert separator == "]" and len(key) == 3
                row["key"] = key
            elif field == '"question"':
                row["question"] = json.loads(first)
            else:
                skip(first)
            separator = next(tokens)
            if separator == "}":
                break
            assert separator == ","
        assert row.keys() == {"key", "question"}
        yield row
        separator = next(tokens)
        if separator == "]":
            return
        assert separator == ","


def episodes(split):
    grouped = defaultdict(list)
    for row in public_rows(split):
        group = grouped[tuple(row["key"][:2])]
        assert not group or group[-1]["key"][2] < row["key"][2]
        group.append(row)
    n_dialogues, n_turns, _ = SIZES[split]
    assert (len(grouped), sum(map(len, grouped.values()))) == (n_dialogues, n_turns)
    return list(grouped.values())


def output_dir(split):
    assert split in SIZES
    return HERE / split


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(stream)


def hash_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)
