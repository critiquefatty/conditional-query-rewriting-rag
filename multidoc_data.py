"""Read the English MultiDoc2Dial v1.0 documents and official validation dialogues.

The upstream ZIP is cached locally. No train or test dialogues are read.
Run `python3 multidoc_data.py` to download, verify and inspect the dataset.
"""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = "https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip"
ARCHIVE = Path(__file__).resolve().parent / ".runtime" / "multidoc" / "multidoc2dial.zip"
ARCHIVE_SHA256 = "f0c034c249663d7b3cb08b19cf2cc2c3d101372485be982621d4711931a1ce00"
ARCHIVE_BYTES = 6868509
MAX_WORDS = 100


def verify_archive(path):
    content = path.read_bytes()
    if len(content) != ARCHIVE_BYTES or hashlib.sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The MultiDoc2Dial download differs from the official pinned archive.")


def ensure_archive():
    if ARCHIVE.exists():
        verify_archive(ARCHIVE)
        return ARCHIVE
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with urlopen(SOURCE, timeout=180) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        verify_archive(temporary)
        temporary.replace(ARCHIVE)
    finally:
        temporary.unlink(missing_ok=True)
    return ARCHIVE


def group_spans(document):
    """Build contiguous, nonoverlapping chunks; never split a labelled span."""
    current, words = [], 0
    for span in sorted(document["spans"].values(), key=lambda s: (s["start_sp"], int(s["id_sp"]))):
        length = len(span["text_sp"].split())
        if current and words + length > MAX_WORDS:
            yield current
            current, words = [], 0
        current.append(span)
        words += length
    if current:
        yield current


def passages_for_document(domain, document):
    doc_id = document["doc_id"]
    doc_key = hashlib.sha256((domain + "\0" + doc_id).encode()).hexdigest()[:14]
    for number, spans in enumerate(group_spans(document), start=1):
        body = document["doc_text"][spans[0]["start_sp"]:spans[-1]["end_sp"]]
        yield {
            "id": f"{domain}/{doc_key}/{number}",
            "domain": domain,
            "doc_id": doc_id,
            "title": document["title"],
            "text": body,
            "span_ids": [str(s["id_sp"]) for s in spans],
            "spans": [{"id": str(s["id_sp"]), "text": s["text_sp"]} for s in spans],
        }


def read_dialogue(domain, dialogue):
    turns = []
    for turn in dialogue["turns"]:
        turns.append({
            "role": turn["role"],
            "turn_id": turn["turn_id"],
            "text": turn["utterance"],
            "da": turn["da"],
            "refs": [
                {"doc_id": ref["doc_id"], "span_id": str(ref["id_sp"])}
                for ref in turn["references"]
            ],
        })
    return {"id": dialogue["dial_id"], "domain": domain, "turns": turns}


def load_dataset():
    with ZipFile(ensure_archive()) as archive:
        with archive.open("multidoc2dial/multidoc2dial_doc.json") as f:
            documents = json.load(f)["doc_data"]
        with archive.open("multidoc2dial/multidoc2dial_dial_validation.json") as f:
            validation = json.load(f)["dial_data"]
    passages = [
        passage for domain, docs in documents.items() for doc in docs.values()
        for passage in passages_for_document(domain, doc)
    ]
    dialogues = [
        read_dialogue(domain, dialogue)
        for domain, group in validation.items() for dialogue in group
    ]
    return passages, dialogues


if __name__ == "__main__":
    passages, dialogues = load_dataset()
    print(f"{len({(p['domain'], p['doc_id']) for p in passages})} documents, "
          f"{len(passages)} passages, {len(dialogues)} validation dialogues")
