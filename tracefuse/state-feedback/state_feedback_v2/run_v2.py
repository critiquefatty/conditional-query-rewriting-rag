"""Public-only, matched-window closed-loop inference for the five frozen arms."""
import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from decode_hook import aligned_prompt, answer_batch, passage_weights
from protocol_v2 import (ARMS, BATCH_EPISODES, FROZEN, HERE, MODEL, ROOT, SCREEN,
                         SIZES, episodes, output_dir, sha256, write_json)

sys.path[:0] = [str(ROOT), str(FROZEN / "retriever"), str(FROZEN / "retriever/tracefuse")]
from dense_model import DenseConfig, DenseIndex, DenseV42
from history_bm25.model import BCARScale, K_RET, ScaleIndex, branches, is_refusal, top_k
from multidoc_eval import BM25, WORD, tokens
from reader_probe import Probe, candidate_set
from replay_hybrid import Scores, text_key
import window_index


ALPHA = .65
DENSE_CONFIG = DenseConfig(beta_cos=28., theta0=-4., w_out=36., w_in=5., rho=.97)


@dataclass
class Dialogue:
    lex: BCARScale
    sem: DenseV42
    history: list = field(default_factory=list)
    sparse: dict = field(default_factory=dict)
    vector: np.ndarray | None = None


@dataclass
class Job:
    dialogue: Dialogue
    question: str
    lex: object
    dense: object
    prior: np.ndarray
    pool: np.ndarray
    row: dict
    rerank_prompt: list | None = None
    reading: list | None = None
    layout: list | None = None


def load(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save_rows(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def elapsed(start):
    return 1000 * (perf_counter() - start)


class Retrieval:
    def __init__(self, groups):
        wanted = {r["question"] for group in groups for r in group}
        passages = load(FROZEN / "passages.json")
        questions = load(FROZEN / "queries.json")
        ids = [i for i, q in enumerate(questions) if q in wanted]
        texts = [questions[i] for i in ids]
        assert set(texts) == wanted
        with np.load(FROZEN / "vectors.npz", allow_pickle=False) as vectors:
            self.passage_vectors, qvecs = vectors["p"], vectors["v"][ids]
        self.qvec = dict(zip(texts, qvecs))
        self.index = ScaleIndex(BM25(passages))
        self.dense = DenseIndex(self.index, Scores(self.passage_vectors, qvecs, [text_key(q) for q in texts]))
        self.profile = load(FROZEN / "retriever/history_bm25/profiles.json")["retrieved"]
        # Windows.distribution uses the precomputed embeddings with explicit search inputs.
        # Disable Encoder construction so even an accidental queries() call cannot encode.
        with patch.object(window_index, "encoder", return_value=(None, None, None)):
            self.windows = window_index.Windows(ROOT / "official_source", ROOT / "md_windows")
        assert len(self.windows.ps) == len(passages)
        assert all((a["title"], a["text"]) == (b["title"], b["text"]) for a, b in zip(self.windows.ps, passages))

    def new_dialogue(self):
        return Dialogue(BCARScale.from_profile(self.index, self.profile), DenseV42(self.dense, DENSE_CONFIG))

    @lru_cache(maxsize=10000)
    def search(self, q):
        return [((Counter(tokens(q)), self.qvec[q]), 1.)]

    @lru_cache(maxsize=40000)
    def anchor(self, q, pid):
        return self.windows.choose(pid, self.search(q))

    def read(self, q, pid, width):
        return self.windows.read(pid, self.anchor(q, pid), width)

    def reading_start(self, q, pid):
        return min(max(0, self.anchor(q, pid) - (100 - 55) // 2), max(0, len(self.windows.words[pid]) - 100))

    def sparse_fresh(self, d, q, raw):
        if not d.sparse:
            return raw, 0.
        index, beta = self.index, d.lex.config.beta0
        weights = {term: u * index.idf[term] for term, u in d.sparse.items()}
        scores = np.zeros(index.n)
        for term, w in weights.items():
            ids, counts, denominators = index.postings[term]
            scores[ids] += w * 2.2 * counts / denominators
        state_lc = scores * math.sqrt(sum(w*w for w in weights.values())) / sum(weights.values())
        _, peak, _ = index.raw_evidence(q, beta)
        gate = float(np.clip(1. - peak, .20, 1.))
        scale = .25 * gate * (1. if len(tokens(q)) <= 8 else .5)
        likelihood = raw.query.length_corrected + scale * state_lc
        _, switched, _ = branches(beta * likelihood, top_k(likelihood, K_RET), None, 1.)
        mixed = switched if raw.stayed is None else (1 - raw.p_switch) * raw.stayed + raw.p_switch * switched
        return replace(raw, probability=mixed, switched=switched), scale

    def dense_fresh(self, d, raw):
        if d.vector is None:
            return raw, 0.
        query, beta = raw.query, d.sem.config.beta_cos
        scale = .20 * float(np.clip((.76 - query.peak) / .16, .15, 1.))
        fresh = query.cosine + scale * (self.passage_vectors @ d.vector)
        _, switched, _ = branches(beta * fresh, top_k(fresh, K_RET), None, 1.)
        _, _, stayed = branches(beta * query.cosine, query.active, raw.stay_prior, raw.p_switch)
        mixed = switched if stayed is None else (1 - raw.p_switch) * stayed + raw.p_switch * switched
        return replace(raw, probability=mixed), scale

    def retrieve(self, d, source, turn, arm):
        q = source["question"]
        lex_raw, dense_raw = d.lex.retrieve(q), d.sem.retrieve(q)
        a, lambda_l = self.sparse_fresh(d, q, lex_raw)
        b, lambda_d = self.dense_fresh(d, dense_raw)
        lex_fields = ("p_switch", "p_switch_raw", "e_in", "e_out", "novel", "g_raw")
        dense_fields = ("p_switch", "p_switch_raw", "inside", "outside", "gain")
        assert all(getattr(a, f) == getattr(lex_raw, f) for f in lex_fields)
        assert all(getattr(b, f) == getattr(dense_raw, f) for f in dense_fields)
        assert a.query is lex_raw.query and a.stayed is lex_raw.stayed and a.stay_prior is lex_raw.stay_prior
        assert b.query is dense_raw.query and b.stay_prior is dense_raw.stay_prior

        prior = (1 - ALPHA)*a.probability + ALPHA*b.probability
        prior_rank = top_k(prior, 12)
        pool = candidate_set((a.probability, b.probability, None, None), alpha=ALPHA)
        lex5, dense5 = top_k(a.probability, 5), top_k(b.probability, 5)
        margin = float(prior[pool[0]] - prior[pool[1]])
        mass = float(prior[pool[:6]].sum() / (prior[pool].sum() + 1e-12))
        candidates = 12
        if arm == 4 and turn >= 2:
            candidates = 0 if margin >= .28 else 6 if mass >= .80 else 12
        row = dict(key=source["key"], turn=turn, prior=prior_rank.tolist(), pool=pool.tolist(),
                   lex5=lex5.tolist(), dense5=dense5.tolist(), lex_p_switch=a.p_switch, dense_p_switch=b.p_switch,
                   lex_p_switch_raw=a.p_switch_raw, dense_p_switch_raw=b.p_switch_raw,
                   lex_raw_gain=a.g_raw, dense_raw_gain=b.gain, lex_e_in=a.e_in, lex_e_out=a.e_out,
                   lex_novel=a.novel, dense_inside=b.inside, dense_outside=b.outside,
                   p_switch_raw_query_parity=True, effective_gain_raw_query_parity=True,
                   lex_confidence=d.lex.confidence, dense_confidence=d.sem.confidence,
                   prior_margin=margin, top6_mass=mass, rerank_candidates=candidates, lambda_l=lambda_l,
                   lambda_d=lambda_d, shifted_windows=0,
                   top1_doc_disagreement=bool(self.index.doc[lex5[0]] != self.index.doc[dense5[0]]))
        return Job(d, q, a, b, prior, pool, row)

    def update(self, job, arm, answer, alpha):
        d, a, b, row = job.dialogue, job.lex, job.dense, job.row
        refused = is_refusal(answer) or "insufficient evidence" in answer.casefold()
        frozen = arm != 0 and refused
        rank = row["ranking"]
        attention = passage_weights(alpha, job.layout) if alpha is not None else None
        row.update(refusal=refused, frozen=frozen, attention_weights=None if attention is None else attention.tolist(),
                   lex_applied_gain=0. if frozen else a.g_raw, dense_applied_gain=0. if frozen else b.gain,
                   sparse_terms_added=[], dense_state_updated=False, empty_attention=arm != 0 and attention is None)
        prior_states = (d.lex.belief, d.lex.confidence, d.sem.belief, d.sem.confidence, d.sparse, d.vector)
        if not frozen:
            if arm in (1, 3, 4) and attention is not None:
                d.lex._update(a, observation(a.probability, rank, attention), a.g_raw)
                d.sem.update(b, observation(b.probability, rank, attention))
            else:
                gain = d.lex.observe_retrieved(a, self.profile["source"])
                row["lex_applied_gain"] = float(gain)
                d.sem.observe_retrieved(b, b.rank())
            if arm in (2, 3, 4) and attention is not None:
                row["sparse_terms_added"] = self.sparse_update(d, attention, alpha, job.layout)
                vector = unit_vector(attention @ self.passage_vectors[rank])
                d.vector = vector if d.vector is None else unit_vector(.55*d.vector + .45*vector)
                row["dense_state_updated"] = True
        else:
            after = (d.lex.belief, d.lex.confidence, d.sem.belief, d.sem.confidence, d.sparse, d.vector)
            assert all(x is y for x, y in zip(prior_states, after))
        row["sparse_state_size"] = len(d.sparse)
        d.history.append((job.question, answer))

    def sparse_update(self, d, attention, alpha, layouts):
        terms = Counter()
        idf = self.index.idf
        for weight, layout in zip(attention, layouts):
            if weight >= .15:
                for token, word, fraction in layout.words:
                    if len(word) >= 2 and word in idf:
                        terms[word] += float(alpha[layout.start + token]) * fraction
        best = sorted((t for t in terms if terms[t] > 0), key=lambda t: (-terms[t]*idf[t], t))[:8]
        z = sum(terms[t]*idf[t] for t in best)
        state = {t: .60 * v for t, v in d.sparse.items()}
        for t in best:
            state[t] = state.get(t, 0.) + terms[t]*idf[t]/z
        keep = sorted(state, key=lambda t: (-state[t]*idf[t], t))[:12]
        d.sparse = {t: state[t] for t in keep}
        return best


def observation(probability, ranking, attention):
    attributed = dict(zip(ranking, attention))
    support = sorted(set(top_k(probability, 5)) | {p for p, w in attributed.items() if w >= .25})
    updated = np.zeros_like(probability)
    updated[support] = [probability[p] * (1 + 2*attributed.get(p, 0.)) for p in support]
    return updated / updated.sum()


def unit_vector(v):
    length = np.linalg.norm(v)
    assert length > 0
    return (v / length).astype(np.float32)


def run_batch(active, retrieve, reader, arm, turn):
    wall = perf_counter()
    clock = perf_counter()
    jobs = []
    for dialogue, row in active:
        job = retrieve.retrieve(dialogue, row, turn, arm)
        candidates = job.row["rerank_candidates"]
        if candidates:
            previews = [retrieve.read(job.question, pid, 55) for pid in job.pool[:candidates]]
            job.rerank_prompt = reader.select_prompt(job.question, dialogue.history[-2:], previews, [])
        jobs.append(job)
    retrieval_ms = elapsed(clock)

    shortlisted = [job for job in jobs if job.rerank_prompt is not None]
    logits = []
    rerank_ms = 0.
    rerank_width = 0
    if shortlisted:
        prompts = [job.rerank_prompt for job in shortlisted]
        rerank_width = max(map(len, prompts))
        clock = perf_counter()
        logits = reader.logits(prompts)
        rerank_ms = elapsed(clock)

    clock = perf_counter()
    ranks = iter(logits)
    for job in jobs:
        row = job.row
        count = row["rerank_candidates"]
        if count:
            filtered = job.pool[:count]
            z = next(ranks)[:count]
            scores = np.log(job.prior[filtered].clip(1e-30)) + .25*z
            ranking = filtered[np.argsort(-scores, kind="stable")[:5]]
        else:
            ranking = job.pool[:5]
            z = np.empty(0)
        excerpts = [retrieve.read(job.question, pid, 100) for pid in ranking]
        row.update(ranking=ranking.tolist(), z=z.tolist(), excerpts=excerpts,
                   offsets_words=[retrieve.reading_start(job.question, pid) for pid in ranking],
                   rerank_tokens=len(job.rerank_prompt or ()), rerank_padded_tokens=rerank_width if count else 0,
                   rerank_ms=rerank_ms / len(shortlisted) if count else 0.)
    retrieval_ms += elapsed(clock)

    clock = perf_counter()
    for job in jobs:
        excerpts = job.row["excerpts"]
        if arm:
            job.reading, job.layout = aligned_prompt(reader, job.question, job.dialogue.history[-2:],
                                                     excerpts, WORD, tokens, align=arm >= 2)
        else:
            job.reading = reader.prompt(job.question, job.dialogue.history[-2:], excerpts)
    prompt_ms = elapsed(clock)
    answers, _, attention, measured_gpu_ms = answer_batch(reader, [job.reading for job in jobs], bool(arm))
    gen_ms = elapsed(clock)

    clock = perf_counter()
    n = len(jobs)
    for job, (answer, ids), alpha in zip(jobs, answers, attention):
        job.row.update(answer=answer, answer_tokens=len(ids), extra_forward_passes=0,
                       extra_decode_tokens=0, extra_bge_calls=0)
        retrieve.update(job, arm, answer, alpha)
    retrieval_ms += elapsed(clock)
    total = elapsed(wall)
    allocated_state = (total - gen_ms - rerank_ms) / n
    assert allocated_state + 1e-7 >= retrieval_ms / n
    for job in jobs:
        job.row.update(retrieval_state_ms=allocated_state, gen_with_hook_ms=gen_ms/n,
                       hook_overhead_ms=measured_gpu_ms/n, gen_prompt_ms=prompt_ms/n, total_ms=total/n,
                       active_batch=n)
    return jobs


def frozen_manifest():
    files = [
        HERE / "run_v2.py", HERE / "protocol_v2.py", HERE / "decode_hook.py", HERE / "launch_v2.sh",
        ROOT / "reader_probe.py", ROOT / "reader_loop.py", ROOT / "window_index.py",
        FROZEN / "retriever/history_bm25/model.py", FROZEN / "retriever/history_bm25/profiles.json",
        FROZEN / "retriever/tracefuse/dense_model.py", FROZEN / "retriever/tracefuse/replay_hybrid.py",
        FROZEN / "retriever/multidoc_eval.py", FROZEN / "passages.json", FROZEN / "queries.json",
        FROZEN / "vectors.npz", ROOT / "md_windows/manifest.json", ROOT / "md_windows/vectors.npy",
        ROOT / "md_windows/offsets.npy", MODEL / "config.json", MODEL / "generation_config.json",
        MODEL / "tokenizer.json", MODEL / "tokenizer_config.json", MODEL / "VERIFIED",
        MODEL.parent / "model_manifest.json",
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def run(split, arm):
    parity = load(HERE / "hook_parity.json")
    assert parity["passed"] and parity["hook_sha256"] == sha256(HERE / "decode_hook.py")
    groups = episodes(split)
    out = output_dir(split)
    out.mkdir(exist_ok=True)
    raw_path = out / f"{ARMS[arm]}.jsonl"
    config_path = raw_path.with_suffix(".config.json")
    config = dict(split=split, arm=ARMS[arm], batch_episodes=BATCH_EPISODES, model=str(MODEL),
                  dtype="BF16", attention="SDPA", frozen_sha256=frozen_manifest())
    if split == "E":
        trigger = load(HERE / "stage2_decision.json")
        assert trigger["triggered"] and ARMS[arm] in trigger["requested_arms"]
        assert config["frozen_sha256"] == trigger["frozen_sha256"]
    if config_path.exists():
        assert load(config_path) == config
    else:
        assert not raw_path.exists()
        write_json(config_path, config)

    done = read_rows(raw_path) if raw_path.exists() else []
    done_keys = {tuple(r["key"]) for r in done}
    if len(done_keys) == SIZES[split][1]:
        assert len(done) == len(done_keys)
        print("already committed", split, ARMS[arm], len(done), flush=True)
        return
    baseline = None
    if split == "dev" and arm == 0:
        baseline = {tuple(r["key"]): r for r in read_rows(SCREEN / "arm0_baseline.jsonl")}
        assert len(baseline) == SIZES[split][1]

    retrieve = Retrieval(groups)
    reader = Probe(str(MODEL))
    assert next(reader.net.parameters()).dtype == torch.bfloat16
    assert reader.net.config._attn_implementation == "sdpa"
    reader.answer([reader.prompt("What does the excerpt say?", [], ["A permit must be renewed."])])
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for i in range(0, len(groups), BATCH_EPISODES):
        streams = groups[i:i + BATCH_EPISODES]
        stream_keys = {tuple(r["key"]) for group in streams for r in group}
        if stream_keys <= done_keys:
            continue
        assert not stream_keys & done_keys
        dialogues = [retrieve.new_dialogue() for _ in streams]
        for j in range(max(map(len, streams))):
            active = [(d, group[j]) for d, group in zip(dialogues, streams) if j < len(group)]
            for job in run_batch(active, retrieve, reader, arm, j+1):
                row = job.row
                if baseline is not None:
                    expected = baseline[tuple(row["key"])]
                    for name in ("prior", "pool", "ranking", "offsets_words", "excerpts"):
                        assert row[name] == expected[name], (row["key"], name, row[name], expected[name])
                done.append(row)
        save_rows(raw_path, done)
        print(split, ARMS[arm], "dialogues", min(i+BATCH_EPISODES, len(groups)), "/", len(groups),
              "turns", len(done), "wall_s", round(elapsed(start)/1000, 2),
              "peak_mib", round(torch.cuda.max_memory_allocated()/2**20, 2), flush=True)
    assert len(done) == SIZES[split][1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("arm", type=int, choices=range(len(ARMS)))
    args = parser.parse_args()
    run(args.split, args.arm)
