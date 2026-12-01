"""Run the five fixed multi-turn retrieval methods and export compact per-turn evidence."""
import argparse
import hashlib
import inspect
import json
import os
import sqlite3
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from demo import MODEL_NAME, ROOT, chat_client
from multidoc_data import ARCHIVE_SHA256, ensure_archive, load_dataset, read_dialogue
from multidoc_eval import BM25, Rewriter, history_line, method_queries

METHOD_IDS = ["current", "concat", "rewrite", "recent2", "selective"]
CACHE_DIR = ROOT / ".runtime/multidoc"
OUTPUT_DIR = ROOT / "data/benchmark"
# Changing the query definitions, indexing or scoring starts a new checkpoint.
PROTOCOL = "multidoc-bm25-five-methods-v1"


def load_split(split):
    passages, validation = load_dataset()
    if split == "validation":
        return passages, validation
    with ZipFile(ensure_archive()) as archive:
        with archive.open("multidoc2dial/multidoc2dial_dial_test.json") as source:
            groups = json.load(source)["dial_data"]
    return passages, [read_dialogue(domain, item) for domain, values in groups.items() for item in values]


def scored_turns(dialogue):
    history = []
    previous_docs = set()
    turns = dialogue["turns"]
    for pos, turn in enumerate(turns):
        if turn["role"] == "agent" and history:
            history[-1]["answer"] = (history[-1]["answer"] + " " + turn["text"]).strip()
        if turn["role"] != "user":
            continue
        followup = turns[pos + 1] if pos + 1 < len(turns) else None
        if followup and followup["role"] == "agent" and followup["refs"]:
            docs = {ref["doc_id"] for ref in followup["refs"]}
            group = "first" if not previous_docs else "continued" if previous_docs & docs else "switched"
            yield turn, history, followup, group
            previous_docs = docs
        history.append({"turn": len(history) + 1, "question": turn["text"], "answer": ""})


def connect(path):
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA busy_timeout=60000")
    return db


def atomic_text(target, text):
    tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def score(ranked, domain, refs):
    return next((n for n, (p, _) in enumerate(ranked, 1) if p["domain"] == domain
                 and any((p["doc_id"], span) in refs for span in p["span_ids"])), None)


def retry_local(call):
    for attempt in range(3):
        try:
            return call()
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class RobustRewriter:
    """Use the pilot's two attempts first; constrain only previously malformed outputs."""
    def __init__(self, endpoint, model_name, db, run_signature):
        self.endpoint = endpoint
        self.model_name = model_name
        self.db = db
        self.run_signature = run_signature
        self.chat = chat_client(endpoint, model_name)
        self.pilot = Rewriter(self.capture, model_name, db)

    def capture(self, prompt):
        if self.first_prompt is None:
            self.first_prompt = prompt
        return retry_local(lambda: self.chat(prompt))

    def __call__(self, question, context):
        self.first_prompt = None
        try:
            return self.pilot(question, context)
        except ValueError:
            if self.first_prompt is None:
                raise
        schema = {"type": "object", "properties": {"query": {"type": "string"}},
                  "required": ["query"], "additionalProperties": False}
        payload = {"model": self.model_name, "temperature": 0, "max_tokens": 480,
                   "messages": [{"role": "system", "content": "按用户指定的 JSON 格式输出，仅使用给定材料。"},
                                {"role": "user", "content": self.first_prompt}],
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "query_rewrite", "strict": True, "schema": schema}}}
        req = Request(self.endpoint + "/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})

        def generate():
            with urlopen(req, timeout=120) as response:
                choice = json.load(response)["choices"][0]["message"]["content"]
            query = json.loads(choice)["query"].strip()
            if not query or len(query) > 1600 or not any(c.isascii() and c.isalpha() for c in query):
                raise RuntimeError("Constrained Qwen response did not contain a valid English query.")
            return query

        query = retry_local(generate)
        key = hashlib.sha256((self.model_name + "\n" + self.first_prompt).encode()).hexdigest()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO rewrites VALUES (?,?)", (key, query))
            self.db.execute("INSERT OR IGNORE INTO repairs VALUES (?,?)", (self.run_signature, key))
        return query


class Run:
    def __init__(self, args, passages):
        self.index = BM25(passages)
        self.local = threading.local()
        self.endpoint = args.base_url.rstrip("/")
        self.model = args.model
        self.server = self.endpoint.rsplit("/v1", 1)[0]
        self.rewrite_path = CACHE_DIR / "rewrites.sqlite"
        self.check_path = CACHE_DIR / "benchmark.sqlite"
        signature = "\n".join((PROTOCOL, args.split, args.model, ARCHIVE_SHA256,
                              (ROOT / "multidoc_eval.py").read_text(),
                              inspect.getsource(scored_turns), inspect.getsource(score),
                              inspect.getsource(Run.evaluate)))
        self.signature = hashlib.sha256(signature.encode()).hexdigest()
        for path in (self.rewrite_path, self.check_path):
            with connect(path) as db:
                db.execute("PRAGMA journal_mode=WAL")
                if path == self.check_path:
                    db.execute("""CREATE TABLE IF NOT EXISTS turns
                               (run TEXT, dialogue_id TEXT, turn_id INTEGER, result TEXT,
                                PRIMARY KEY(run,dialogue_id,turn_id))""")
                else:
                    db.execute("CREATE TABLE IF NOT EXISTS repairs (run TEXT,key TEXT,PRIMARY KEY(run,key))")

    def init_worker(self):
        self.local.rewrites = connect(self.rewrite_path)
        self.local.check = connect(self.check_path)
        self.local.rewrite = RobustRewriter(self.endpoint, self.model, self.local.rewrites, self.signature)

    @lru_cache(maxsize=30000)
    def token_count(self, text):
        if not text:
            return 0
        payload = json.dumps({"content": text, "add_special": False}).encode()
        request = Request(self.server + "/tokenize", data=payload, headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=90) as response:
                    return len(json.load(response)["tokens"])
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    def evaluate(self, dialogue):
        rows = []
        saved = dict(self.local.check.execute(
            "SELECT turn_id,result FROM turns WHERE run=? AND dialogue_id=?",
            (self.signature, dialogue["id"])))
        for turn, history, answer, group in scored_turns(dialogue):
            if turn["turn_id"] in saved:
                rows.append(json.loads(saved[turn["turn_id"]]))
                continue
            question = turn["text"]
            # Compute every arm before looking at the current answer or its evidence.
            alternatives = method_queries(question, history, self.index, self.local.rewrite)
            pairs = [h for h in history if h["question"] and h["answer"]][-2:]
            recent = [{"turn": h["turn"], "detail": history_line(h)} for h in pairs]
            context = "\n".join(x["detail"] for x in recent)
            alternatives.insert(3, (self.local.rewrite(question, context), recent))
            references = {(r["doc_id"], str(r["span_id"])) for r in answer["refs"]}
            arms = {}
            rankings = {}
            for method, (query, used) in zip(METHOD_IDS, alternatives):
                if query not in rankings:
                    rankings[query] = self.index.search(query)
                ranked = rankings[query]
                arms[method] = {
                    "query": query, "hits": [p["id"] for p, _ in ranked],
                    "rank": score(ranked, dialogue["domain"], references),
                    "history_turns": [h["turn"] for h in used],
                    "history_tokens": self.token_count("\n".join(h["detail"] for h in used)),
                }
            record = {"domain": dialogue["domain"], "dialogue_id": dialogue["id"],
                      "turn_id": turn["turn_id"], "turn_number": len(history) + 1,
                      "question": question, "reference_answer": answer["text"],
                      "gold_refs": [{"doc_id": doc, "span_id": span} for doc, span in sorted(references)],
                      "dialogue_act": answer["da"], "stratum": group, "methods": arms}
            with self.local.check:
                self.local.check.execute("INSERT OR REPLACE INTO turns VALUES (?,?,?,?)",
                                         (self.signature, dialogue["id"], turn["turn_id"], compact(record)))
            rows.append(record)
        return rows


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def metrics(rows):
    results = {}
    for method in METHOD_IDS:
        arms = [r["methods"][method] for r in rows]
        positions = [a["rank"] for a in arms]
        first = positions.count(1)
        five = len(positions) - positions.count(None)
        results[method] = {
            "hit1_count": first, "hit5_count": five, "hit1": first / len(rows), "hit5": five / len(rows),
            "mrr5": sum(1/r for r in positions if r) / len(rows),
            "mean_history_tokens": statistics.mean(a["history_tokens"] for a in arms),
        }
    return {"turns": len(rows), "methods": results}


def verify_pilot(rows):
    pilot = json.loads((ROOT / "data/multidoc_results.json").read_bytes())
    table = {(r["dialogue_id"], r["turn_id"]): r for r in rows}
    pilot_rows = []
    for dialogue in pilot["dialogues"]:
        for turn in dialogue["turns"]:
            row = table[dialogue["id"], turn["turn_id"]]
            pilot_rows.append(row)
            for previous in turn["methods"]:
                arm = row["methods"][previous["id"]]
                if (arm["query"], arm["hits"], arm["rank"]) != (
                        previous["query"], [h["id"] for h in previous["hits"]], previous["rank"]):
                    raise ValueError(f"Pilot mismatch at {dialogue['id']} turn {turn['turn_id']} {previous['id']}")
    recent = metrics(pilot_rows)["methods"]["recent2"]
    baseline = CACHE_DIR / "pilot_recent2_summary.json"
    if baseline.exists():
        previous = json.loads(baseline.read_bytes())["metrics"]["recent2"]
        for key in ("hit1_count", "hit5_count", "mrr5"):
            if abs(previous[key] - recent[key]) > 1e-9:
                raise ValueError(f"Recent2 pilot metric mismatch: {key}")
    return len(pilot_rows)


def benchmark(args):
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    passages, dialogues = load_split(args.split)
    engine = Run(args, passages)
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers, initializer=engine.init_worker) as executor:
        futures = [executor.submit(engine.evaluate, d) for d in dialogues]
        try:
            for count, future in enumerate(as_completed(futures), 1):
                rows.extend(future.result())
                if count % 10 == 0 or count == len(futures):
                    print(f"{args.split} {count}/{len(futures)} dialogues, {len(rows)} turns, "
                          f"{(time.monotonic() - start)/60:.1f} min", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    rows.sort(key=lambda r: (r["domain"], r["dialogue_id"], r["turn_id"]))
    expected = sum(1 for d in dialogues for _ in scored_turns(d))
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete benchmark: {len(rows)} / {expected}")
    comparison = verify_pilot(rows) if args.split == "validation" else None
    report = {"split": args.split, "model": args.model, "archive_sha256": ARCHIVE_SHA256,
              "protocol": PROTOCOL, "run_signature": engine.signature,
              "dialogues": len(dialogues), "indexed_passages": len(passages),
              "pilot_turns_verified": comparison, "all": metrics(rows)}
    with connect(engine.rewrite_path) as db:
        report["unique_format_repairs"] = db.execute(
            "SELECT count(*) FROM repairs WHERE run=?", (engine.signature,)).fetchone()[0]
    for field in ("stratum", "domain"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[field]].append(row)
        report["by_" + field] = {k: metrics(v) for k, v in grouped.items()}
    dest = OUTPUT_DIR / (args.split + "_turns.jsonl")
    atomic_text(dest, "".join(compact(r) + "\n" for r in rows))
    atomic_text(OUTPUT_DIR / (args.split + "_summary.json"), json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--base-url", required=True, help="Local llama.cpp OpenAI endpoint ending in /v1")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if urlsplit(args.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("This benchmark uses the project's local model and tokenizer.")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    benchmark(args)
