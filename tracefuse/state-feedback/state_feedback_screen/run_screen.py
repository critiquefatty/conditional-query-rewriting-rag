"""Closed-loop dev64 inference. Only public questions, corpus and frozen ranks enter here."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / "independent_probes_v1"
MODEL = ROOT / "bpef_v1/verified_model"
sys.path[:0] = [str(ROOT), str(FROZEN / "retriever"), str(FROZEN / "retriever/tracefuse")]

from dense_model import DenseConfig, DenseIndex, DenseV42
from history_bm25.model import BCARScale, ScaleIndex, is_refusal, softmax, top_k
from multidoc_eval import BM25, tokens
from reader_probe import Probe, candidate_set
from replay_hybrid import Scores, text_key
from retrieval_screen import check_dense, dense_retrieve_detailed, lexical_retrieve, standard_update, update_calibrated
from window_index import Windows

ARMS = ("arm0_baseline", "arm1_calib_filter", "arm2_transition_bank",
        "arm3_dual_space_state", "arm4_attn_window_state")
CFG = DenseConfig(beta_cos=28., theta0=-4., w_out=36., w_in=5., rho=.97)


def load(path):
    return json.loads(path.read_bytes())


def dev_inputs():
    text = (FROZEN / "panels.json").read_text(encoding="utf8")
    # Decode only the dev array. The other split is never parsed or evaluated.
    pos = text.index("[", text.index('"dev"'))
    data, _ = json.JSONDecoder().raw_decode(text, pos)
    rows = [{"key": r["key"], "question": r["question"], "hist": r["hist"]} for r in data]
    by_key = {tuple(r["key"]): r["question"] for r in rows}
    assert len(rows) == len(by_key) == 444
    cache = load(ROOT / "gap_replication/turns.json")
    assert by_key == {tuple(r["key"]): r["question"] for r in cache}
    episodes = defaultdict(list)
    for row in rows:
        episode = episodes[tuple(row["key"][:2])]
        assert not episode or episode[-1]["key"][2] < row["key"][2]
        episode.append(row)
    assert len(episodes) == 64
    return list(episodes.values())


def refusal(answer):
    # Reader.SYSTEM emits this literal, which the legacy regex does not match.
    return is_refusal(answer) or "insufficient evidence" in answer.casefold()


@dataclass
class Dialogue:
    lex: BCARScale
    sem: DenseV42
    history: list = field(default_factory=list)
    alpha: float = .65
    bank: dict = field(default_factory=dict)
    last_read: dict = field(default_factory=dict)
    sparse: dict = field(default_factory=dict)
    vector: np.ndarray | None = None


def dump(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)


def elapsed(start):
    return (perf_counter() - start) * 1000


def window_start(win, pid, anchor, width):
    return anchor if width == 55 else min(max(0, anchor - (width - 55) // 2), max(0, len(win.words[pid]) - width))


def check_prior(prior, raw, expected, key):
    # The upstream panel generator uses stable, passage-index tie breaking.
    default = np.argsort(-prior)[:12]
    assert raw.tolist() == expected, (key, raw.tolist(), expected)
    assert np.array_equal(prior[default], prior[raw]), (key, default.tolist(), expected)
    return default.tolist() == expected


def main(args):
    arm = args.arm
    name = ARMS[arm] + ("_smoke" if args.smoke else "")
    path = HERE / f"{name}.jsonl"
    episodes = dev_inputs()
    requested = {r["question"] for episode in episodes for r in episode}
    if args.smoke:
        episodes = episodes[:2]
    done = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    config = HERE / f"{name}.config.json"
    files = [Path(__file__), HERE / "retrieval_screen.py", ROOT / "reader_probe.py", ROOT / "reader_loop.py",
             ROOT / "window_index.py", FROZEN / "retriever/history_bm25/model.py",
             FROZEN / "retriever/history_bm25/profiles.json", FROZEN / "retriever/tracefuse/dense_model.py",
             FROZEN / "passages.json", FROZEN / "queries.json", FROZEN / "vectors.npz",
             ROOT / "md_windows/manifest.json", MODEL / "VERIFIED"]
    if arm >= 2:
        import additional_feedback as feedback
        files.append(Path(feedback.__file__))
    metadata = dict(arm=ARMS[arm], batch=args.batch, smoke=args.smoke, model=str(MODEL),
                    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if args.check_parity:
        assert arm == 0 and not args.smoke
    elif config.exists():
        assert load(config) == metadata, config
    else:
        assert not done, path
        config.write_text(json.dumps(metadata, indent=2), encoding="utf8")

    passages = load(FROZEN / "passages.json")
    qs = load(FROZEN / "queries.json")
    take = [i for i, q in enumerate(qs) if q in requested]
    assert len({qs[i] for i in take}) == len(requested)
    with np.load(FROZEN / "vectors.npz", allow_pickle=False) as vec:
        passage_vecs, query_vecs = vec["p"], vec["v"][take]
    qs = [qs[i] for i in take]
    qvec = dict(zip(qs, query_vecs))
    index = ScaleIndex(BM25(passages))
    dense = DenseIndex(index, Scores(passage_vecs, query_vecs, [text_key(q) for q in qs]))
    profile = load(FROZEN / "retriever/history_bm25/profiles.json")["retrieved"]
    if args.check_parity:
        literal_matches = 0
        dense_max = 0.
        for episode in episodes:
            lex, sem = BCARScale.from_profile(index, profile), DenseV42(dense, CFG)
            for source in episode:
                q = source["question"]
                a, (b, _, _) = lex.retrieve(q), dense_retrieve_detailed(sem, q)
                dense_max = max(dense_max, check_dense(b, sem, q))
                prior = .35 * a.probability + .65 * b.probability
                literal_matches += check_prior(prior, np.argsort(-prior, kind="stable")[:12],
                                               source["hist"], source["key"])
                standard_update(lex, sem, a, b, profile)
        print("CPU baseline check", sum(map(len, episodes)), "stable matches,", literal_matches,
              "default-sort matches, tie-only differences,", dense_max, "dense max abs error", flush=True)
        return
    win = Windows(ROOT / "official_source", ROOT / "md_windows")
    assert len(win.ps) == len(passages) and all(
        (a["title"], a["text"]) == (b["title"], b["text"]) for a, b in zip(win.ps, passages))

    @lru_cache(maxsize=10000)
    def search(q):
        return [((Counter(tokens(q)), qvec[q]), 1.)]

    @lru_cache(maxsize=40000)
    def anchors(q, pid):
        scores = win.distribution(pid, search(q))
        order = np.argsort(-scores, kind="stable")
        return [(int(win.offsets[win.at[pid][ix], 1]), float(scores[ix])) for ix in order[:2]]

    assert (MODEL / "VERIFIED").is_file()
    net = Probe(str(MODEL))
    assert next(net.net.parameters()).dtype == torch.bfloat16
    attention = feedback.Attention(net) if arm == 4 else None
    # Identical warm-up on both devices and for every arm, outside measurement.
    net.answer([net.prompt("What does the excerpt say?", [], ["A permit must be renewed."])])
    torch.cuda.reset_peak_memory_stats()
    start_run = perf_counter()
    done_keys = {tuple(row["key"]) for row in done}
    attn_checks = 0
    for start in range(0, len(episodes), args.batch):
        streams = episodes[start:start + args.batch]
        stream_keys = {tuple(r["key"]) for stream in streams for r in stream}
        if stream_keys <= done_keys:
            continue
        assert not stream_keys & done_keys, "Only fully committed batches can resume"
        dialogs = [Dialogue(BCARScale.from_profile(index, profile), DenseV42(dense, CFG)) for _ in streams]
        for turn in range(max(map(len, streams))):
            active = [(d, stream[turn]) for d, stream in zip(dialogs, streams) if turn < len(stream)]
            count = len(active)
            wall = perf_counter()
            transitions = [None] * count
            telemetry = [{} for _ in active]
            extra_time = np.zeros(count)
            extra_tokens = np.zeros(count, dtype=int)
            if arm == 2 and turn:
                transitions, telemetry, ms = feedback.transition_batch(net, active, index, passages, qvec)
                extra_time += ms / count
                extra_tokens += 1
            jobs = []
            retrieve_clock = perf_counter()
            for i, (d, source) in enumerate(active):
                q = source["question"]
                sparse = cosine = None
                if arm == 3 and (d.sparse or d.vector is not None):
                    sparse, cosine, telemetry[i] = feedback.native_scores(d, q, passage_vecs)
                a = lexical_retrieve(d.lex, q, transitions[i], sparse)
                b, fresh, stayed = dense_retrieve_detailed(d.sem, q, transitions[i], cosine)
                prior = (1 - d.alpha) * a.probability + d.alpha * b.probability
                raw = np.argsort(-prior, kind="stable")[:12]
                pool = candidate_set((a.probability, b.probability, None, None), alpha=d.alpha)
                lex5, dense5 = top_k(a.probability, 5), top_k(b.probability, 5)
                row = dict(key=source["key"], turn=turn+1, prior=raw.tolist(), pool=pool.tolist(),
                           lex5=lex5.tolist(), dense5=dense5.tolist(), alpha_t=d.alpha,
                           lex_switch=a.p_switch, dense_switch=b.p_switch, lex_confidence=d.lex.confidence,
                           dense_confidence=d.sem.confidence, prior_peak=float(prior[raw[0]]),
                           prior_margin=float(prior[raw[0]] - prior[raw[1]]),
                           top1_doc_disagreement=bool(index.doc[lex5[0]] != index.doc[dense5[0]]))
                previews = [win.read(pid, anchors(q, pid)[0][0], 55) for pid in pool]
                jobs.append((a, b, fresh, stayed, prior, pool, row, sparse is not None, previews))
            retrieval_ms = elapsed(retrieve_clock)
            if arm == 0:
                for (d, source), (_, b, _, _, prior, _, row, _, _) in zip(active, jobs):
                    row["dense_parity_max_abs"] = check_dense(b, d.sem, source["question"])
                    row["prior_default_sort_parity"] = check_prior(
                        prior, np.asarray(row["prior"]), source["hist"], source["key"])
                    row["prior_parity"] = True

            clock = perf_counter()
            prompts = [net.select_prompt(source["question"], d.history[-2:], job[-1], []) for (d, source), job in zip(active, jobs)]
            zz = net.logits(prompts)
            rerank_ms = elapsed(clock)
            clock = perf_counter()
            readings = []
            for (d, source), (_, _, _, _, prior, pool, row, _, _), z in zip(active, jobs, zz):
                q = source["question"]
                score = np.log(prior[pool].clip(1e-30)) + .25 * z
                ranking = pool[np.argsort(-score, kind="stable")[:5]]
                excerpts, starts, shifts = [], [], []
                for pid in ranking:
                    current = anchors(q, pid)
                    anchor = current[0][0]
                    if arm == 4:
                        anchor = feedback.choose_read_anchor(win, pid, current, d.last_read, window_start)
                    start_word = window_start(win, pid, anchor, 100)
                    starts.append(start_word)
                    shifts.append(start_word != window_start(win, pid, current[0][0], 100))
                    excerpts.append(win.read(pid, anchor, 100))
                row.update(ranking=ranking.tolist(), z=z.tolist(), offsets_words=starts, excerpts=excerpts)
                if arm == 4:
                    row["shifted_windows"] = sum(shifts)
                readings.append(net.prompt(q, d.history[-2:], excerpts))
            retrieval_ms += elapsed(clock)
            clock = perf_counter()
            answers = net.answer(readings)
            gen_ms = elapsed(clock)
            refused = [refusal(ans) for ans, _ in answers]

            native_updates = {}
            if arm == 3:
                native_updates, ms, lengths, cpu_ms = feedback.distill_batch(net, active, jobs, answers, refused, win)
                retrieval_ms += cpu_ms
                for i, length in lengths.items():
                    extra_time[i] += ms / len(lengths)
                    extra_tokens[i] = length
            attn_weights = {}
            if arm == 4:
                for i, (((d, source), job), (_, ids)) in enumerate(zip(zip(active, jobs), answers)):
                    if refused[i] or len(ids) == 0:
                        continue
                    row = job[6]
                    clock = perf_counter()
                    verify = args.smoke and attn_checks < 2
                    attn_weights[i] = attention.attribute(readings[i], ids, row["excerpts"], verify=verify)
                    extra_time[i] += elapsed(clock)
                    if verify:
                        attn_checks += 1
                        print("attention exact verification", attn_checks, source["key"],
                              "peak_memory_mib", round(torch.cuda.max_memory_allocated() / 2**20, 1), flush=True)

            clock = perf_counter()
            turn_rows = []
            for i, ((d, source), job, z, (ans, ids)) in enumerate(zip(active, jobs, zz, answers)):
                a, b, fresh, stayed, _, pool, row, native_lex, _ = job
                row.update(answer=ans, answer_tokens=len(ids), refusal=refused[i], telemetry=telemetry[i])
                if arm == 1:
                    d.alpha, row["telemetry"] = update_calibrated(
                        d.lex, d.sem, a, b, fresh, stayed, pool, softmax(z.astype(float)), d.alpha, index.doc, refused[i])
                    row["telemetry"]["alpha_next"] = d.alpha
                elif arm == 0 or (arm in (2, 3) and not refused[i]):
                    standard_update(d.lex, d.sem, a, b, profile, native_lex)
                if arm == 3 and i in native_updates:
                    row["telemetry"].update(feedback.update_native(d, native_updates[i], index))
                if i in attn_weights:
                    row["telemetry"].update(feedback.update_attention(d, a, b, row, attn_weights[i], win))
                d.history.append((source["question"], ans))
                turn_rows.append(row)
            retrieval_ms += elapsed(clock)
            wall_ms = elapsed(wall)
            shared_overhead = max(0., (wall_ms - retrieval_ms - rerank_ms - gen_ms - extra_time.sum()) / count)
            for i, row in enumerate(turn_rows):
                row.update(retrieval_state_ms=retrieval_ms / count + shared_overhead,
                           rerank_ms=rerank_ms/count, gen_ms=gen_ms/count,
                           extra_llm_ms=float(extra_time[i]), extra_llm_tokens=int(extra_tokens[i]),
                           total_ms=(retrieval_ms + rerank_ms + gen_ms)/count + shared_overhead + float(extra_time[i]),
                           batch_wall_ms=wall_ms, active_batch=count)
                done.append(row)
        dump(path, done)
        print(name, "dialogues", min(start+args.batch, len(episodes)), "/", len(episodes), "turns", len(done),
              "wall_s", round(elapsed(start_run)/1000, 1), "peak_mib",
              round(torch.cuda.max_memory_allocated()/2**20, 1), flush=True)
    if arm == 4 and args.smoke:
        assert attn_checks == 2, "Need two non-refusal exact-attention checks"
    assert len(done) == (sum(map(len, episodes)) if args.smoke else 444)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", type=int, choices=range(5))
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-parity", action="store_true")
    main(parser.parse_args())
