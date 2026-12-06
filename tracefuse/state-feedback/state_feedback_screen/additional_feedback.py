"""Transition, native-space and answer-token attention feedback for dev64."""
from collections import Counter
import re
from time import perf_counter

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward, repeat_kv

from history_bm25.model import softmax, top_k
from multidoc_eval import tokens
from retrieval_screen import Transition

TRANSITION = """Classify the current conversational move. Output exactly one letter.
S: Continue the exact same narrow point or adjacent detail in the active document.
D: Keep the active document or topic but ask about a different section, condition, or requirement.
N: Switch to a new document or topic that is not active or archived.
R: Return to an earlier archived topic or document."""
DISTILL = ("List up to 8 exact key terms or entities from the excerpts and question that identify the active "
           "topic and any open follow-up condition. Output a comma-separated list with no explanation.")


def chat(net, instruction, content):
    messages = [dict(role="system", content=instruction), dict(role="user", content=content)]
    return net.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)


def unit(vector):
    return vector / np.linalg.norm(vector).clip(1e-12)


def anchor(d, index):
    belief = d.lex.belief if d.lex.belief is not None else d.sem.belief
    if belief is None:
        return None, None
    doc = int(np.bincount(index.doc, weights=belief, minlength=index.n_docs).argmax())
    positions = np.flatnonzero(index.doc == doc)
    return doc, positions


@torch.inference_mode()
def transition_batch(net, active, index, passages, qvec):
    start = perf_counter()
    ids = [net.tok.encode(c, add_special_tokens=False) for c in "SDNR"]
    assert all(len(x) == 1 for x in ids) and len(set(x[0] for x in ids)) == 4
    titles = {int(doc): passages[int(i)]["title"] for i, doc in reversed(list(enumerate(index.doc)))}
    anchors = [anchor(d, index) for d, _ in active]
    prompts = []
    for ((d, row), (doc, _)) in zip(active, anchors):
        history = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in d.history[-2:])
        archived = "; ".join(titles[k] for k in reversed(d.bank)) or "(none)"
        content = (f"Conversation:\n{history}\nActive document: {titles.get(doc, '(none)')}\n"
                   f"Archived documents: {archived}\nCurrent question: {row['question']}")
        prompts.append(chat(net, TRANSITION, content))
    toks, mask = net.batch(prompts)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    out = net.net(input_ids=toks, attention_mask=mask, position_ids=pos, logits_to_keep=1, use_cache=False)
    logits = out.logits[:, -1, [x[0] for x in ids]].float().cpu().numpy()
    llm_ms = (perf_counter() - start) * 1000
    transitions, telemetry = [], []
    for (d, row), (doc, positions), z in zip(active, anchors, logits):
        pi = softmax(z.astype(float))
        if not d.bank:
            pi[3] = 0.
            pi /= pi.sum()
        same, different, new, returning = pi
        archived = bool(new > .55 and doc is not None and d.lex.confidence > .15)
        if archived:
            banked = d.bank.pop(doc, None)
            vectors = d.sem.index.scores.passages[positions]
            vector = unit(d.lex.belief[positions] @ vectors)
            d.bank[doc] = (d.lex.belief.copy(), d.lex.confidence,
                           d.sem.belief.copy() if d.sem.belief is not None else None, d.sem.confidence, vector)
            if len(d.bank) > 3:
                del d.bank[next(iter(d.bank))]
        picked = None
        if d.bank and returning > .20:
            picked = max(reversed(d.bank), key=lambda k: float(d.bank[k][4] @ qvec[row["question"]]))
            slot = d.bank.pop(picked)
            d.bank[picked] = slot
            weight = min(.85, returning)
            for model, saved, confidence in ((d.lex, slot[0], slot[1]), (d.sem, slot[2], slot[3])):
                if saved is None:
                    continue
                model.belief = saved.copy() if model.belief is None else (1 - weight) * model.belief + weight * saved
                model.confidence = max(model.confidence, weight * confidence)
        doc_weight = .45 * same + .75 * different + .55 * (new + returning)
        lex_seq = .85 * same + .15 * different + .50 * (new + returning)
        dense_seq = .45 * same + .10 * different + .34 * (new + returning)
        transition = Transition(doc_weight, lex_seq, dense_seq, 2 * new - 1.5 * (same + different))
        transitions.append(transition)
        telemetry.append(dict(zip(("pi_S", "pi_D", "pi_N", "pi_R"), pi.tolist())) |
                         dict(archived=archived, returned=picked is not None, bank_size=len(d.bank),
                              return_doc=picked, anchor_doc=doc, doc_weight=float(doc_weight),
                              lex_seq=float(lex_seq), dense_seq=float(dense_seq), logit_shift=float(transition.logit_shift)))
    return transitions, telemetry, llm_ms


def native_scores(d, q, passage_vectors):
    index = d.lex.index
    lexq, denseq = index.query(q), d.sem.index.query(q)
    raw_max = float(lexq.raw[lexq.active[0]])
    peak_l = raw_max / index.scale
    short = float(np.clip((12 - len(tokens(q))) / 5, 0., 1.))
    weak = max(float(np.clip((.70 - peak_l) / .70, 0., 1.)),
               float(np.clip((.76 - denseq.peak) / .16, 0., 1.)))
    strength = max(short, weak)
    lam_l = float(np.clip(.25 * (1. - min(1., peak_l)), .05, .25)) * strength
    lam_d = float(.20 * np.clip((.76 - denseq.peak) / .16, .15, 1.)) * strength
    sparse = cosine = None
    if d.sparse and lam_l > 0:
        sparse = np.zeros(index.n)
        for term, weight in d.sparse.items():
            positions, frequencies, denominators = index.postings[term]
            sparse[positions] += weight * index.idf[term] * 2.2 * frequencies / denominators
        corrected_peak = float(lexq.length_corrected[lexq.active[0]]) if raw_max > 0 else index.scale / 4
        sparse *= lam_l * corrected_peak / sparse.max()
    if d.vector is not None and lam_d > 0:
        cosine = lam_d * (passage_vectors @ d.vector).astype(float)
    return sparse, cosine, dict(g_state=.35 * strength, lambda_L=lam_l if sparse is not None else 0.,
                                lambda_D=lam_d if cosine is not None else 0.,
                                sparse_terms_before=len(d.sparse))


@torch.inference_mode()
def distill_batch(net, active, jobs, answers, refused, win):
    indices = [i for i, freeze in enumerate(refused) if not freeze]
    if not indices:
        return {}, 0., {}, 0.
    clock = perf_counter()
    prompts = []
    for i in indices:
        q, ans = active[i][1]["question"], answers[i][0]
        excerpts = jobs[i][6]["excerpts"][:2]
        prompts.append(chat(net, DISTILL, f"Question: {q}\nAnswer: {ans}\nExcerpts:\n" + "\n".join(excerpts)))
    toks, mask = net.batch(prompts)
    out = net.net.generate(toks, attention_mask=mask, do_sample=False, max_new_tokens=16, pad_token_id=net.pad)
    output_ids = out[:, toks.shape[1]:].tolist()
    llm_ms = (perf_counter() - clock) * 1000
    clock = perf_counter()
    grounded, lengths, updates, counts = {}, {}, {}, {}
    stop_ids = net.net.generation_config.eos_token_id
    stops = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids or [])
    for i, ids in zip(indices, output_ids):
        eos = next((j for j, token in enumerate(ids) if token in stops), len(ids))
        lengths[i] = min(eos + 1, len(ids))
        proposed = list(dict.fromkeys(tokens(net.tok.decode(ids[:eos], skip_special_tokens=True))))
        q = active[i][1]["question"]
        excerpts = jobs[i][6]["excerpts"][:2]
        available = set(tokens(q + " " + " ".join(excerpts)))
        idf = active[i][0].lex.index.idf
        grounded[i] = [term for term in proposed if term in available and term in idf]
        counts[i] = len(proposed)
        updates[i] = (grounded[i], None, counts[i])
    valid = [i for i in indices if grounded[i]]
    if valid:
        vec, _ = win.encoder.encode([" ".join(grounded[i]) for i in valid], 64, 12)
        for i, vector in zip(valid, vec):
            updates[i] = (grounded[i], unit(vector), counts[i])
    return updates, llm_ms, lengths, (perf_counter() - clock) * 1000


def update_native(d, update, index):
    terms, vector, proposed = update
    weights = Counter({term: .60 * weight for term, weight in d.sparse.items()})
    weights.update(terms)
    ordered = sorted(weights, key=lambda term: (-weights[term] * index.idf[term], term))[:12]
    d.sparse = {term: weights[term] for term in ordered}
    if vector is not None:
        d.vector = vector if d.vector is None else unit(.55 * d.vector + .45 * vector)
    return dict(grounded_tokens=len(terms), proposed_tokens=proposed, sparse_terms_after=len(d.sparse),
                grounded_terms=terms, native_vector_updated=vector is not None)


class Attention:
    """Measure exact causal QK mass on answer positions at the last two layers."""

    def __init__(self, net):
        self.net = net
        self.model = net.net.model
        self.layers = [layer.self_attn for layer in self.model.layers[-2:]]
        assert len(self.layers) == 2 and all(layer.sliding_window is None for layer in self.layers)

    def excerpt_spans(self, prompt, excerpts):
        tok = self.net.tok
        text = tok.decode(prompt, clean_up_tokenization_spaces=False)
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert encoded.input_ids == prompt, "Reading prompt must round-trip for exact token offsets"
        headers = [f"[{i+1}] " for i in range(len(excerpts))]
        block = "\n".join(header + ex for header, ex in zip(headers, excerpts))
        prefix = "\nExcerpts:\n"
        start = text.rindex(prefix + block + "\nCurrent question: ") + len(prefix)
        spans = []
        for header, ex in zip(headers, excerpts):
            start += len(header)
            end = start + len(ex)
            found = [(i, max(a, start) - start, min(b, end) - start)
                     for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > start]
            assert found and [x[0] for x in found] == list(range(found[0][0], found[-1][0]+1))
            spans.append(found)
            start = end + 1
        return spans

    @torch.inference_mode()
    def attribute(self, prompt, answer, excerpts, verify=False):
        spans = self.excerpt_spans(prompt, excerpts)
        device = next(self.model.parameters()).device
        seq = torch.tensor([prompt + answer], device=device)
        context_len = len(prompt)
        length = seq.shape[-1]
        positions = torch.arange(length, device=device)
        future = positions[None, :] > positions[context_len:, None]
        measured = []

        def capture(layer, args, kwargs):
            hidden = kwargs["hidden_states"]
            shape = (*hidden.shape[:-1], -1, layer.head_dim)
            q = layer.q_norm(layer.q_proj(hidden).view(shape)).transpose(1, 2)
            k = layer.k_norm(layer.k_proj(hidden).view(shape)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
            keys = repeat_kv(k, layer.num_key_value_groups)
            score = (q[:, :, context_len:] @ keys.transpose(-1, -2)) * layer.scaling
            score = score.masked_fill(future, torch.finfo(score.dtype).min)
            weights = torch.softmax(score, dim=-1, dtype=torch.float32).to(q.dtype)
            if verify:
                value = layer.v_proj(hidden).view(shape).transpose(1, 2)
                full_future = positions[None, :] > positions[:, None]
                mask = torch.zeros((length, length), device=device, dtype=q.dtype)
                mask.masked_fill_(full_future, torch.finfo(q.dtype).min)
                _, expected = eager_attention_forward(layer, q, k, value, mask[None, None], layer.scaling)
                torch.testing.assert_close(weights, expected[:, :, context_len:], atol=5e-4, rtol=8e-3)
            measured.append(weights.float().mean(dim=(0, 1, 2))[:context_len])

        handles = [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in self.layers]
        try:
            self.model(input_ids=seq, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        assert len(measured) == 2
        mean = torch.stack(measured).mean(0).cpu().numpy().astype(float)
        masses = [sum(mean[i] for i, _, _ in span) for span in spans]
        weights = np.asarray(masses) / sum(masses)
        return weights, spans, mean


def choose_read_anchor(win, pid, candidates, last_read, start_fn):
    best = candidates[0][0]
    if pid not in last_read or len(win.words[pid]) <= 140 or len(candidates) < 2:
        return best
    _, _, old_start, old_end = last_read[pid]
    current = start_fn(win, pid, best, 100)
    overlap = max(0, min(old_end, current+100) - max(old_start, current))
    alternative, score = candidates[1]
    if overlap > 75 and score >= .85 * candidates[0][1]:
        return alternative
    return best


def update_attention(d, a, b, row, attribution, win):
    weights, spans, mean = attribution
    rank = row["ranking"]
    mass = np.zeros_like(a.probability)
    mass[rank] = weights
    strong = np.asarray(rank)[weights >= .25]
    for probability, update in ((a.probability, lambda o: d.lex._update(a, o, a.g_raw)),
                                (b.probability, lambda o: d.sem.update(b, o))):
        positions = np.union1d(top_k(probability, 5), strong)
        observation = np.zeros_like(probability)
        observation[positions] = probability[positions] * (1. + 2. * mass[positions])
        observation /= observation.sum()
        update(observation)
    centers, half_masses = [], []
    for k, (pid, start, passage_mass, span) in enumerate(zip(rank, row["offsets_words"], weights, spans)):
        title_length = len(win.ps[pid]["title"]) + 3
        words = list(re.finditer(r"\S+", row["excerpts"][k][title_length:]))
        split = min(50, max(1, len(words)//2)) if len(words) < 100 else 50
        boundary = title_length + (words[split].start() if len(words) > split else len(row["excerpts"][k]))
        first = sum(mean[i] for i, lo, hi in span if hi > title_length and (lo+hi)/2 < boundary)
        second = sum(mean[i] for i, lo, hi in span if hi > title_length and (lo+hi)/2 >= boundary)
        center = start + (split//2 if first >= second else (split+len(words))//2)
        centers.append(center)
        denom = max(first + second, 1e-30)
        half_masses.append([float(first/denom), float(second/denom)])
        if passage_mass >= .20:
            d.last_read[pid] = (center, float(passage_mass), start, start+len(words))
    return dict(attention_weights=weights.tolist(), window_centers=centers, window_half_masses=half_masses,
                attention_max=float(weights.max()), attention_passages_ge_025=int(np.sum(weights >= .25)),
                attention_passages_ge_020=int(np.sum(weights >= .20)))
