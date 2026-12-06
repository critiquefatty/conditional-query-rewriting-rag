"""Capture Qwen3 predictor rows while the actual generation keeps SDPA."""
from contextlib import ExitStack
from dataclasses import dataclass
import re
from time import perf_counter

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from protocol_v2 import MAX_NEW


@dataclass(frozen=True)
class Excerpt:
    start: int
    end: int
    # Entries map a local subword index to a whole lexical word and its share.
    words: tuple


def aligned_prompt(reader, question, history, excerpts, word_pattern, tokenize_words, align=True):
    from reader_loop import SYSTEM

    past = "\n".join("User: " + q + "\nAssistant: " + a for q, a in history[-2:])
    prefix = "Conversation:\n" + past + "\nExcerpts:\n"
    pieces = [prefix]
    slots = []
    cursor = len(prefix)
    for i, excerpt in enumerate(excerpts, 1):
        marker = f"[{i}] "
        if i > 1:
            marker = "\n" + marker
        pieces.extend((marker, excerpt))
        cursor += len(marker)
        slots.append((cursor, cursor + len(excerpt)))
        cursor += len(excerpt)
    pieces.append("\nCurrent question: " + question)
    user = "".join(pieces)
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=user)]
    rendered = reader.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    user_start = rendered.index(user)
    encoded = reader.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    layouts = []
    for (lo, hi), excerpt in zip(slots, excerpts):
        lo += user_start
        hi += user_start
        indices = [i for i, (a, b) in enumerate(offsets) if a < hi and b > lo]
        assert indices and indices == list(range(indices[0], indices[-1] + 1))
        start, end = indices[0], indices[-1] + 1
        words = []
        if align:
            token = start
            for match in re.finditer(word_pattern.pattern, excerpt, word_pattern.flags | re.IGNORECASE):
                terms = tokenize_words(match[0])
                if not terms:
                    continue
                assert len(terms) == 1
                a, b = lo + match.start(), lo + match.end()
                while token < end and offsets[token][1] <= a:
                    token += 1
                idx = token
                while idx < end and offsets[idx][0] < b:
                    x, y = offsets[idx]
                    overlap = min(y, b) - max(x, a)
                    if overlap > 0:
                        # Whitespace at a BPE boundary is not another word.
                        visible = len(re.sub(r"\s", "", rendered[x:y]))
                        words.append((idx - start, terms[0], overlap / max(1, visible)))
                    idx += 1
        layouts.append(Excerpt(start, end, tuple(words)))
    assert all(a.end <= b.start for a, b in zip(layouts, layouts[1:]))
    return ids, layouts


def passage_weights(alpha, layouts):
    if alpha is None:
        return None
    mass = np.array([alpha[e.start:e.end].sum(dtype=np.float64) for e in layouts])
    assert np.isfinite(mass).all() and mass.sum() > 0
    return mass / mass.sum()


def decode(reader, ids):
    for i, token in enumerate(ids):
        if token in reader.tok.all_special_ids:
            ids = ids[:i]
            break
    return reader.tok.decode(ids, skip_special_tokens=True).strip(), ids


class DecodeHook:
    """Accumulate predictor rows only after their generated target is known valid."""

    def __init__(self, reader, mask, track_time):
        self.reader = reader
        self.batch, self.width = mask.shape
        self.valid = torch.nn.functional.pad(mask.bool(), (0, MAX_NEW), value=True)
        self.special = torch.tensor(reader.tok.all_special_ids, device=mask.device)
        self.accumulator = torch.zeros_like(mask, dtype=torch.float32)
        self.live = torch.ones(self.batch, device=mask.device, dtype=torch.bool)
        self.pending = torch.zeros_like(self.accumulator)
        self.calls = 0
        self.q = {}
        self.timings = [] if track_time else None

    def start_timer(self):
        if self.timings is None:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def stop_timer(self, start):
        if start is not None:
            stop = torch.cuda.Event(enable_timing=True)
            stop.record()
            self.timings.append((start, stop))

    def commit(self, token):
        start = self.start_timer()
        self.live &= (token[:, None] != self.special[None, :]).all(-1)
        self.accumulator.add_(self.pending * self.live[:, None])
        self.pending.zero_()
        self.stop_timer(start)

    def begin_step(self, module, args, kwargs):
        if self.calls:
            ids = kwargs["input_ids"]
            assert ids.shape[1] == 1
            self.commit(ids[:, 0])
        self.calls += 1

    def capture(self, layer):
        def capture_last_query(_module, _inputs, output):
            self.q[layer] = output[:, -1:, :].transpose(1, 2)
        return capture_last_query

    def accumulate(self, module, args, kwargs, result):
        start = self.start_timer()
        q = self.q.pop(module.layer_idx)
        cos, sin = (x[:, None, -1:, :] for x in kwargs["position_embeddings"])
        q = q * cos + rotate_half(q) * sin
        cache = kwargs["past_key_value"]
        k = cache.key_cache[module.layer_idx] if hasattr(cache, "key_cache") else cache.layers[module.layer_idx].keys
        assert k.shape[-2] == self.width + self.calls - 1
        # Grouped multiplication has the same head order as repeat_kv, without
        # materializing four copies of the full cached key matrix.
        q = q.reshape(self.batch, k.shape[1], module.num_key_value_groups, module.head_dim)
        logits = torch.matmul(q, k.transpose(-1, -2)) * module.scaling
        logits.masked_fill_(~self.valid[:, None, None, :k.shape[-2]], float("-inf"))
        attn = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
        self.pending.add_(attn[..., :self.width].mean((1, 2), dtype=torch.float32))
        self.stop_timer(start)

    def register(self, stack):
        net = self.reader.net
        assert net.config._attn_implementation == "sdpa" and len(net.model.layers) == 36
        stack.callback(net.register_forward_pre_hook(self.begin_step, with_kwargs=True).remove)
        for layer in net.model.layers[-2:]:
            attn = layer.self_attn
            assert attn.sliding_window is None
            stack.callback(attn.q_norm.register_forward_hook(self.capture(attn.layer_idx)).remove)
            stack.callback(attn.register_forward_hook(self.accumulate, with_kwargs=True).remove)

    def result(self, generated, answers, lengths):
        assert self.calls == generated.shape[1]
        self.commit(generated[:, -1])
        values = self.accumulator.cpu().numpy()
        vectors = [v[self.width - n:] / (2 * len(ids)) if ids else None
                   for v, n, (_, ids) in zip(values, lengths, answers)]
        duration = sum(a.elapsed_time(b) for a, b in self.timings) if self.timings else 0.
        return vectors, duration


@torch.inference_mode()
def answer_batch(reader, prompts, enabled, track_time=True):
    toks, mask = reader.batch(prompts)
    hook = DecodeHook(reader, mask, track_time) if enabled else None
    with ExitStack() as stack:
        if hook is not None:
            hook.register(stack)
        result = reader.net.generate(toks, attention_mask=mask, do_sample=False,
                                     max_new_tokens=MAX_NEW, pad_token_id=reader.pad, use_cache=True)
    generated = result[:, toks.shape[1]:]
    raw = generated.tolist()
    answers = [decode(reader, ids) for ids in raw]
    if hook is None:
        return answers, raw, [None] * len(answers), 0.
    vectors, duration = hook.result(generated, answers, list(map(len, prompts)))
    return answers, raw, vectors, duration
