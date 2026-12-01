"""Compare four English conversational retrieval methods on MultiDoc2Dial validation."""

import argparse
import hashlib
import heapq
import json
import math
import os
import random
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from demo import MODEL_NAME, ROOT, inference


METHODS = (("current", "仅当前轮"), ("concat", "历史拼接"),
           ("rewrite", "常规改写"), ("selective", "选择性改写"))
STOPWORDS = set("""
a an and are as at be been but by can could did do does for from had has have how
i if in into is it its me might my of on or our should so than that the their them
then there these they this those to us was we were what when where which who whom
why will with would you your m re s t ll ve d not other also please just know
need want like tell more about get some any help thank thanks yes hi hello alright ok
okay really thing something sure information don don't looking am there
""".split())
POINTERS = re.compile(r"\b(it|its|this|that|those|these|they|them|such|another|else|instead|same|also|yes|no)\b", re.I)
WORD = re.compile(r"[a-z]+|\d+")
TOP_K = 5


def tokens(text):
    return [word for word in WORD.findall(text.lower()) if word not in STOPWORDS]


class BM25:
    def __init__(self, passages):
        self.passages = passages
        self.inverted = defaultdict(list)
        lengths = []
        for position, passage in enumerate(passages):
            words = tokens(passage["title"]) * 2 + tokens(passage["text"])
            lengths.append(len(words))
            for term, count in Counter(words).items():
                self.inverted[term].append((position, count))
        average = max(1, sum(lengths) / len(lengths))
        self.normalizers = [1.2 * (0.25 + 0.75 * size / average) for size in lengths]
        self.idf = {term: math.log(1 + (len(lengths) - len(values) + 0.5) / (len(values) + 0.5))
                    for term, values in self.inverted.items()}

    def search(self, query):
        scores = defaultdict(float)
        for word, times in Counter(tokens(query)).items():
            weight = self.idf.get(word, 0) * (1 + math.log(times))
            for position, count in self.inverted.get(word, ()):
                scores[position] += weight * count * 2.2 / (count + self.normalizers[position])
        ranked = heapq.nsmallest(TOP_K, scores, key=lambda pos: (-scores[pos], pos))
        return [(self.passages[pos], scores[pos]) for pos in ranked]


def history_line(row):
    return f"User: {row['question']}\nAssistant: {row['answer']}"


def choose_history(question, history, idf):
    """Find prior turns by IDF-weighted word overlap; resolve short follow-ups locally."""
    if not history:
        return []
    words = set(tokens(question))
    contextual = bool(POINTERS.search(question)) or len(words) < 4
    candidates = []
    for row in history:
        snippets = re.split(r"(?<=[.!?])\s+", row["answer"].strip())
        def overlap(snippet):
            return sum(idf.get(term, 0) for term in sorted(words.intersection(tokens(snippet))))
        best = max(snippets, key=overlap)
        score = overlap(row["question"]) + overlap(best)
        if score > 0 or (contextual and row is history[-1]):
            # Always keep the immediate referent available for an elliptical follow-up.
            priority = score + (2.0 if contextual and row is history[-1] else 0)
            detail = row["question"]
            if best and (overlap(best) > 0 or contextual):
                detail += "\n" + best
            candidates.append((priority, row["turn"], detail))
    best_two = sorted(candidates, key=lambda item: (-item[0], -item[1]))[:2]
    return [{"turn": number, "detail": detail} for _, number, detail in sorted(best_two, key=lambda item: item[1])]


class Rewriter:
    def __init__(self, model, name, cache):
        self.model = model
        self.name = name
        self.cache = cache
        cache.execute("CREATE TABLE IF NOT EXISTS rewrites (key TEXT PRIMARY KEY, query TEXT NOT NULL)")

    def __call__(self, question, context):
        if not context:
            return question
        prompt = (
            "Write one standalone English search question for retrieving a government help page. "
            "Use the conversation to fill in an omitted topic or reference. Keep all names and conditions "
            "in the latest user's question. If the user has changed topic, use their new topic. "
            "Do not answer or invent facts. Return only a JSON object with the field query. "
            'Example: history "I misplaced my library card", latest "How much does it cost?" '
            'yields {"query":"How much does a replacement library card cost?"}.'
            "\nConversation before the latest question:\n" + context + "\nLatest user question:\n" + question
        )
        key = hashlib.sha256((self.name + "\n" + prompt).encode()).hexdigest()
        found = self.cache.execute("SELECT query FROM rewrites WHERE key=?", (key,)).fetchone()
        if found:
            return found[0]
        for attempt in range(2):
            retry = "\nSupply one nonempty English query string in the JSON field query." if attempt else ""
            raw = self.model(prompt + retry)
            try:
                start = raw.index("{")
                item, _ = json.JSONDecoder().raw_decode(raw[start:])
                query = item["query"].strip()
                if 0 < len(query) <= 1600 and re.search("[A-Za-z]", query):
                    self.cache.execute("INSERT OR REPLACE INTO rewrites VALUES (?,?)", (key, query))
                    self.cache.commit()
                    return query
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
        raise ValueError(f"Qwen returned an invalid English query for {question!r}: {raw[:180]}")


def method_queries(question, history, retriever, rewrite):
    full = [{"turn": row["turn"], "detail": history_line(row)} for row in history]
    selected = choose_history(question, history, retriever.idf)
    context = "\n".join(row["detail"] for row in full)
    small_context = "\n".join(row["detail"] for row in selected)
    return [(question, []), ("\n".join(filter(None, [context, question])), full),
            (rewrite(question, context), full), (rewrite(question, small_context), selected)]


def stratified_sample(dialogues, number, seed):
    by_domain = defaultdict(list)
    for dialogue in sorted(dialogues, key=lambda d: (d["domain"], d["id"])):
        by_domain[dialogue["domain"]].append(dialogue)
    rng = random.Random(seed)
    for group in by_domain.values():
        rng.shuffle(group)
    names = sorted(by_domain)
    rng.shuffle(names)
    selected = []
    while len(selected) < min(number, len(dialogues)):
        for name in names:
            if by_domain[name]:
                selected.append(by_domain[name].pop())
            if len(selected) == number:
                break
    return selected


def evaluation(retriever, dialogues, rewrite):
    by_span = {}
    for passage in retriever.passages:
        for span in passage["spans"]:
            key = (passage["domain"], passage["doc_id"], str(span["id"]))
            by_span[key] = {"id": passage["id"], "title": passage["title"], "text": span["text"],
                            "doc_id": passage["doc_id"], "span_id": str(span["id"])}
    results = []
    for dialogue in dialogues:
        turns = []
        history = []
        transcript = dialogue["turns"]
        for pos, item in enumerate(transcript):
            if item["role"] == "agent":
                if history:
                    history[-1]["answer"] = (history[-1]["answer"] + " " + item["text"]).strip()
                continue
            if item["role"] != "user":
                continue
            question = item["text"]
            next_item = transcript[pos + 1] if pos + 1 < len(transcript) else None
            number = len(history) + 1
            if next_item and next_item["role"] == "agent" and next_item.get("refs"):
                # Submit only the current user utterance and prior human turns to the methods.
                queries = method_queries(question, history, retriever, rewrite)
                rankings = [retriever.search(query) for query, _ in queries]
                references = list(dict.fromkeys((r["doc_id"], str(r["span_id"])) for r in next_item["refs"]))
                gold = [by_span[dialogue["domain"], doc_id, span_id] for doc_id, span_id in references]
                relevant_spans = set(references)
                methods = []
                for (identifier, label), (query, used), ranking in zip(METHODS, queries, rankings):
                    hits = []
                    for passage, score in ranking:
                        relevant = (passage["domain"] == dialogue["domain"] and
                                    any((passage["doc_id"], str(span)) in relevant_spans for span in passage["span_ids"]))
                        hits.append({**{k: passage[k] for k in ("id", "doc_id", "title", "text")},
                                     "score": round(score, 4), "relevant": relevant})
                    rank = next((i for i, hit in enumerate(hits, 1) if hit["relevant"]), None)
                    methods.append({"id": identifier, "label": label, "query": query,
                                    "history_used": used, "hits": hits, "rank": rank})
                turns.append({"turn_id": item["turn_id"], "turn_number": number, "question": question,
                              "answer": next_item["text"], "gold": gold, "methods": methods,
                              "prior_history": [dict(r) for r in history]})
            history.append({"turn": number, "question": question, "answer": ""})
        print(f"{dialogue['domain']} {dialogue['id']}: {len(turns)} scored turns", flush=True)
        results.append({"id": dialogue["id"], "domain": dialogue["domain"], "turns": turns,
                        "transcript": [{k: t[k] for k in ("turn_id", "role", "text")} for t in transcript]})
    return results


def summarize(dialogues):
    ranks = defaultdict(list)
    for dialogue in dialogues:
        for turn in dialogue["turns"]:
            for method in turn["methods"]:
                ranks[method["id"]].append(method["rank"])
    rows = []
    for identifier, label in METHODS:
        values = ranks[identifier]
        if not values:
            raise ValueError("The sampled dialogues have no annotated user/answer pairs.")
        first = sum(r == 1 for r in values)
        top5 = sum(r is not None for r in values)
        rows.append({"id": identifier, "label": label, "hit1": first / len(values),
                     "hit5": top5 / len(values), "hit1_count": first, "hit5_count": top5,
                     "mrr5": sum(1 / r for r in values if r) / len(values)})
    return rows


def main():
    from multidoc_data import load_dataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogues", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", default=os.getenv("RAG_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("RAG_MODEL", MODEL_NAME))
    parser.add_argument("--output", type=Path, default=ROOT / "data/multidoc_results.json")
    args = parser.parse_args()
    if args.dialogues <= 0:
        parser.error("--dialogues must be positive")
    args.offline = False
    passages, all_dialogues = load_dataset()
    selected = stratified_sample(all_dialogues, args.dialogues, args.seed)
    index = BM25(passages)
    cache_path = ROOT / ".runtime/multidoc/rewrites.sqlite"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Index: {len(passages)} passages; validation: {len(all_dialogues)} dialogues", flush=True)
    with inference(args) as (_, model_name, model), sqlite3.connect(cache_path) as cache:
        if model is None:
            raise SystemExit("Start a Qwen chat service with --base-url or install the bundled model.")
        dialogues = evaluation(index, selected, Rewriter(model, model_name, cache))
    result = {"dataset": "MultiDoc2Dial", "split": "validation", "seed": args.seed,
              "model": model_name, "corpus_size": len(passages),
              "document_count": len({(p["domain"], p["doc_id"]) for p in passages}),
              "validation_dialogue_count": len(all_dialogues),
              "dialogue_count": len(dialogues), "turn_count": sum(len(d["turns"]) for d in dialogues),
              "metrics": summarize(dialogues), "dialogues": dialogues}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(result, tmp, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp.name, args.output)
    for row in result["metrics"]:
        print(f"{row['id']:10s}  Hit@1 {row['hit1']:.3f}  Hit@5 {row['hit5']:.3f}  MRR@5 {row['mrr5']:.3f}")


if __name__ == "__main__":
    main()
