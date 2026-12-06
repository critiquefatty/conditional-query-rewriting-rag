"""Mandatory real-dev batched parity and paired latency benchmark."""
import json
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward

from decode_hook import aligned_prompt, answer_batch, passage_weights
from protocol_v2 import HERE, MODEL, ROOT, FROZEN, SCREEN, episodes, sha256, write_json

sys.path[:0] = [str(ROOT), str(FROZEN / "retriever"), str(FROZEN / "retriever/tracefuse")]
from multidoc_eval import WORD, tokens
from reader_probe import Probe


@torch.inference_mode()
def eager_reference(reader, prompts, answers, preserve_sdpa=False):
    """One post-hoc prefill with 34 SDPA layers and 2 eager layers."""
    net = reader.net
    layers = net.model.layers[-2:]
    last = {layer.self_attn.layer_idx for layer in layers}
    name = "state_feedback_v2_eager_reference"
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    predictive = [[] for _ in prompts]
    round1 = [[] for _ in prompts]
    suffix_comparable = [[] for _ in prompts]
    seqs = [p + ids for p, (_, ids) in zip(prompts, answers)]
    toks, mask = reader.batch(seqs)
    position = (mask.cumsum(1) - 1).clamp_min(0)

    def dispatch(module, q, k, v, mask, **kwargs):
        if module.layer_idx not in last:
            return sdpa(module, q, k, v, mask, **kwargs)
        output, weights = eager_attention_forward(module, q, k, v, mask, **kwargs)
        if preserve_sdpa:
            output, _ = sdpa(module, q, k, v, mask, **kwargs)
        return output, weights

    def capture(module, args, result):
        weights = result[1]
        for i, (p, (_, ids)) in enumerate(zip(prompts, answers)):
            pad = toks.shape[1] - len(seqs[i])
            end = pad + len(p)
            m = len(ids)
            pred = weights[i, :, end-1:end+m-1, pad:end].float().mean((0, 1)).cpu().numpy()
            actual = weights[i, :, end:end+m, pad:end].float().mean((0, 1)).cpu().numpy()
            predictive[i].append(pred)
            round1[i].append(actual)
            if m > 1:
                # Shift predictor rows by one and align the m-1 shared answer-Q rows.
                left = weights[i, :, end:end+m-1, pad:end].float()
                right = weights[i, :, end:end+m, pad:end].float()[:, :-1, :]
                suffix_comparable[i].append(float((left-right).abs().max()))

    ALL_ATTENTION_FUNCTIONS[name] = dispatch
    handles = [layer.self_attn.register_forward_hook(capture) for layer in layers]
    net.config._attn_implementation = name
    try:
        net.model(input_ids=toks, attention_mask=mask, position_ids=position, use_cache=False)
    finally:
        net.config._attn_implementation = "sdpa"
        for handle in handles:
            handle.remove()
        del ALL_ATTENTION_FUNCTIONS[name]
    return np_arrays(predictive), np_arrays(round1), suffix_comparable


def np_arrays(values):
    return [np.mean(rows, axis=0) for rows in values]


@torch.inference_mode()
def eager_on_generation_trajectory(reader, prompts, answers):
    """Run a post-hoc eager last-two-layer forward from independent SDPA inputs.

    SDPA's actual post-RoPE Q/K/V are the inputs. Each eager call uses the entire
    cached sequence and an explicit full-sequence causal/left-padding mask.
    No code from the inference hook constructs the reference attention.
    """
    net = reader.net
    layers = {layer.self_attn.layer_idx: layer.self_attn for layer in net.model.layers[-2:]}
    queries = {i: [] for i in layers}
    final_kv = {}
    dispatch = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def capture(module, q, k, v, mask, **kwargs):
        if module.layer_idx in layers:
            queries[module.layer_idx].append(q)
            final_kv[module.layer_idx] = (k, v)
        return dispatch(module, q, k, v, mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    try:
        replay, _, _, _ = answer_batch(reader, prompts, False)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = dispatch
    assert replay == answers
    layers_alpha = [[] for _ in prompts]
    width = max(map(len, prompts))
    for layer, parts in queries.items():
        q = torch.cat(parts, dim=2)
        k, v = final_kv[layer]
        assert q.shape[-2] == k.shape[-2]
        positions = torch.arange(k.shape[-2], device=k.device)
        starts = torch.tensor([width-len(p) for p in prompts], device=k.device)
        keep = (positions[None, None, :] >= starts[:, None, None]) & (
            positions[None, None, :] <= positions[None, :, None])
        mask = torch.zeros(keep.shape, device=k.device, dtype=q.dtype)
        mask.masked_fill_(~keep, torch.finfo(q.dtype).min)
        _, weights = eager_attention_forward(layers[layer], q, k, v, mask[:, None], layers[layer].scaling)
        for i, (p, (_, ids)) in enumerate(zip(prompts, answers)):
            start = width - len(p)
            alpha = weights[i, :, width-1:width+len(ids)-1, start:width].float().mean((0, 1))
            layers_alpha[i].append(alpha.cpu().numpy())
    return np_arrays(layers_alpha)


def timed(reader, prompts, enabled):
    torch.cuda.synchronize()
    start = perf_counter()
    result = answer_batch(reader, prompts, enabled)
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000 / len(prompts), result


def main():
    seed = {tuple(group[0]["key"]): group[0]["question"] for group in episodes("dev")}
    rows = [r for line in (SCREEN / "arm0_baseline.jsonl").read_bytes().splitlines()
            if (r := json.loads(line))["turn"] == 1]
    reader = Probe(str(MODEL))
    assert next(reader.net.parameters()).dtype == torch.bfloat16
    assert reader.net.config._attn_implementation == "sdpa"
    keys, prompts, layouts = [], [], []
    for row in rows:
        key = tuple(row["key"])
        q = seed[key]
        ids, excerpts = aligned_prompt(reader, q, [], row["excerpts"], WORD, tokens)
        assert ids == reader.prompt(q, [], row["excerpts"])
        if len(ids) not in set(map(len, prompts)):
            keys.append(key)
            prompts.append(ids)
            layouts.append(excerpts)
        if len(prompts) == 3:
            break
    assert len(prompts) == len(set(map(len, prompts))) == 3

    _, off = timed(reader, prompts, False)
    _, on = timed(reader, prompts, True)
    answers, raw, real, _ = on
    identical = answers == off[0] and raw == off[1]
    assert all(ids for _, ids in answers)
    assert len({len(ids) for _, ids in answers}) > 1
    eager = eager_on_generation_trajectory(reader, prompts, answers)
    full, round1, overlap = eager_reference(reader, prompts, answers)
    isolated, _, _ = eager_reference(reader, prompts, answers, preserve_sdpa=True)
    details = []
    for i, (alpha, expected, actual, layout) in enumerate(zip(real, eager, round1, layouts)):
        ids = np.concatenate([np.arange(e.start, e.end) for e in layout])
        observed_w = passage_weights(alpha, layout)
        reference_w = passage_weights(expected, layout)
        details.append(dict(key=keys[i], prompt_tokens=len(prompts[i]), left_pad=max(map(len, prompts))-len(prompts[i]),
                            answer_tokens=len(answers[i][1]), answer=answers[i][0], answer_ids=answers[i][1],
                            w_attn_hook=observed_w.tolist(), w_attn_eager=reference_w.tolist(),
                            max_abs_passage=float(np.max(abs(observed_w-reference_w))),
                            independent_teacher_forced_passage_max=float(np.max(abs(observed_w-passage_weights(full[i], layout)))),
                            independent_teacher_forced_excerpt_token_max=float(np.max(abs(alpha[ids]-full[i][ids]))),
                            sdpa_residual_passage_max=float(np.max(abs(observed_w-passage_weights(isolated[i], layout)))),
                            max_abs_excerpt_token=float(np.max(abs(alpha[ids]-expected[ids]))),
                            max_abs_all_prompt_token=float(np.max(abs(alpha-expected))),
                            max_abs_round1_passage=float(np.max(abs(observed_w-passage_weights(actual, layout)))),
                            eager_shared_answer_row_reindex_max=max(overlap[i], default=0.),
                            excerpt_spans_unpadded=[[e.start, e.end] for e in layout],
                            alpha_tok_hook_by_excerpt=[alpha[e.start:e.end].tolist() for e in layout],
                            alpha_tok_eager_by_excerpt=[expected[e.start:e.end].tolist() for e in layout]))
    max_passage = max(row["max_abs_passage"] for row in details)
    max_token = max(row["max_abs_excerpt_token"] for row in details)
    passed = identical and max_passage < .002 and max_token < .002
    print("parity", passed, "answers identical", identical, "passage max", max_passage,
          "excerpt token max", max_token, flush=True)
    print("independent teacher-forced passage maxima",
          [row["independent_teacher_forced_passage_max"] for row in details], flush=True)
    print("independent teacher-forced with SDPA residual passage maxima",
          [row["sdpa_residual_passage_max"] for row in details], flush=True)

    times = []
    if passed:
        for rep in range(4):
            samples = {}
            for enabled in (False, True) if rep % 2 == 0 else (True, False):
                wall, result = timed(reader, prompts, enabled)
                assert result[:2] == off[:2]
                samples[enabled] = (wall, result[3] / len(prompts))
            times.append(dict(off_ms=samples[False][0], on_ms=samples[True][0],
                              paired_overhead_ms=samples[True][0]-samples[False][0],
                              timed_hook_gpu_ms=samples[True][1]))

    proof = dict(passed=passed, batch_size=3, answers_identical=identical, generated_ids_identical=raw == off[1],
                 max_abs_passage=max_passage, max_abs_excerpt_token=max_token, tolerance=.002, examples=details,
                 alignment="predictive rows: final prompt query, then answer queries y0 through y(m-2), excluding EOS targets",
                 eager_reference="post-hoc eager last-2-layer forward with independent Q/K/V captured at SDPA dispatch on the unmodified generation trajectory",
                 teacher_forced_reference="separate prompt+answer full-model prefill with first 34 SDPA layers and last 2 eager layers",
                 independent_teacher_forced_max_abs_passage=max(row["independent_teacher_forced_passage_max"] for row in details),
                 independent_teacher_forced_passed=all(row["independent_teacher_forced_passage_max"] < .002 for row in details),
                 round1_alignment="actual answer query rows y0 through y(m-1); reported separately",
                 inference_extra_model_forwards=0, inference_extra_generated_tokens=0,
                 median_paired_overhead_ms_per_turn=median(x["paired_overhead_ms"] for x in times) if times else None,
                 timings_ms_per_turn=times, hook_sha256=sha256(HERE/"decode_hook.py"),
                 torch=torch.__version__, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(HERE / "hook_parity.json", proof)
    assert passed, proof
    print("paired hook overhead ms/turn", proof["median_paired_overhead_ms_per_turn"], flush=True)


if __name__ == "__main__":
    main()
