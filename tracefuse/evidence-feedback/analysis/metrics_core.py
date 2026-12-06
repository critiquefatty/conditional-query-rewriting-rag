"""Common lexical metrics, evidence accounting and paired cluster bootstrap."""
from bisect import bisect_right
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import re
import string
import unicodedata

import numpy as np

BOOTSTRAPS = 10_000
SEED = 20261205
PUNCT = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")
LITERAL = "insufficient evidence"
ABSTENTION = re.compile(
    r"\binsufficient (?:evidence|information|context|details?|data)\b"
    r"|\b(?:not enough|inadequate) (?:evidence|information|context|details?|data)\b"
    r"|\b(?:no|without) (?:sufficient|adequate|relevant|specific) (?:evidence|information|context|details?)\b"
    r"|\b(?:cannot|can't|can not|could not|unable to)\s+(?:answer|determine|tell|establish|verify|confirm|conclude)\b"
    r"|\b(?:excerpts?|context|(?:provided|available) (?:text|information|sources?|documents?))\b"
    r"[^.!?]{0,45}\b(?:does not|do not|doesn't|don't)\s+"
    r"(?:provide|specify|state|contain|say|mention|establish|indicate|support|include|give)\b",
    re.I,
)
WORD_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
RANK = ("Hit@1", "Hit@5", "MRR@5")
QUALITY = ("Token_F1", "ROUGE-L", "Exact_Match", "Substring_Match", "Explicit_Abstention",
           "Literal_Insufficiency", "Reread_Triggered")
BRIDGE = ("Span_Visible_Any", "Span_Visible_All", "Partial_Span_Token_Recall",
          "Gold_Parent_Token_Precision", "Evidence_Passage_Precision",
          "Evidence_Words", "Evidence_Qwen_Tokens", "Span_Token_Precision")


def normalize(text):
    return tuple(ARTICLES.sub(" ", text.lower().translate(PUNCT)).split())


def lcs(left, right):
    # Bit-parallel LCS gives the same integer result as a dynamic-programming table.
    positions = defaultdict(int)
    for i, word in enumerate(right):
        positions[word] |= 1 << i
    state = 0
    for word in left:
        matches = state | positions[word]
        state = matches & ~(matches - ((state << 1) | 1))
    return state.bit_count()


def answer_metrics(pred, ref):
    left, right = normalize(pred), normalize(ref)
    denom = len(left) + len(right)
    overlap = sum((Counter(left) & Counter(right)).values())
    substring = (any(left[i:i + len(right)] == right for i in range(len(left) - len(right) + 1))
                 if right else not left)
    return dict(zip(QUALITY, (
        2 * overlap / denom if denom else 1.,
        2 * lcs(left, right) / denom if denom else 1.,
        float(left == right), float(substring), float(bool(ABSTENTION.search(pred))),
        float(LITERAL in pred.casefold())
    )))


def rank_metrics(ranking, gold):
    hit = next((i for i, p in enumerate(ranking[:5], 1) if p in gold), 0)
    return dict(zip(RANK, (float(hit == 1), float(hit > 0), 1 / hit if hit else 0.))), hit


def alignable(text):
    return [m.group() for m in WORD_TOKEN.finditer(unicodedata.normalize("NFKC", text))]


class CorpusEvidence:
    """Map actual excerpt bodies to corpus words, then count Qwen subword positions."""
    def __init__(self, passages, tokenizer):
        self.passages = passages
        self.tokenizer = tokenizer

    @lru_cache(maxsize=12_000)
    def words(self, pid):
        return self.passages[pid]["text"].split()

    @lru_cache(maxsize=12_000)
    def token_weights(self, pid):
        words = self.words(pid)
        if not words:
            return ()
        starts = list(np.cumsum([0, *(len(w) + 1 for w in words[:-1])]))
        text = " ".join(words)
        counts = [0] * len(words)
        for a, b in self.tokenizer.encode(text, add_special_tokens=False).offsets:
            if a < b:
                # Leading space is part of many BPE tokens. Attribute it to the next word.
                first_character = a if not text[a].isspace() else min(a + 1, b - 1)
                i = bisect_right(starts, first_character) - 1
                counts[i] += 1
        return tuple(counts)

    def intervals(self, arm, view):
        if "spans" in arm:
            return arm["spans"]
        if "regions" in arm:
            return [[s] for s in arm["regions"]]
        result = []
        for pid, anchor in zip(arm["ranking"], arm.get("offsets", [0] * len(arm["ranking"]))):
            n = len(self.words(pid))
            if view == "full":
                a, b = 0, n
            else:
                a = min(max(0, anchor - 22), max(0, n - 100))
                # Anchor position 0 is the opening and n-100 clamps the long window.
                b = min(n, a + 100)
            result.append([(a, b)])
        return result

    def rendered(self, arm, view):
        if "excerpts" in arm:
            return arm["excerpts"]
        if "texts" in arm:
            return [self.passages[p]["title"] + " | " + s
                    for p, s in zip(arm["ranking"], arm["texts"])]
        result = []
        for p, ranges in zip(arm["ranking"], self.intervals(arm, view)):
            body = self.passages[p]["text"] if view == "full" else " […] ".join(
                " ".join(self.words(p)[a:b]) for a, b in ranges)
            result.append(self.passages[p]["title"] + " | " + body)
        return result

    def shown(self, arm, view, texts):
        found = {}
        exact = self.intervals(arm, view) if view != "provence" else [None] * len(texts)
        for pid, ranges, rendered in zip(arm["ranking"], exact, texts):
            title = self.passages[pid]["title"] + " | "
            if not rendered.startswith(title):
                raise ValueError(f"Excerpt does not have the expected title for {pid}")
            words = self.words(pid)
            if ranges is not None:
                if any(a < 0 or b < a or b > len(words) for a, b in ranges):
                    raise ValueError(f"Invalid source interval for {pid}")
                pieces = [range(a, b) for a, b in ranges]
                reconstructed = " ".join(words[i] for piece in pieces for i in piece)
                actual = " ".join(rendered[len(title):].replace("[…]", "").split())
                if reconstructed != actual:
                    raise ValueError(f"Logged excerpt differs from computed source offsets for {pid}")
            else:
                # Provence prunes noncontiguous sentences and may normalize whitespace.
                # Map ordered normalized surface units back to original word positions.
                original, owner, sizes = [], [], []
                for i, word in enumerate(words):
                    units = alignable(word)
                    sizes.append(len(units))
                    original.extend(units)
                    owner.extend([i] * len(units))
                units_seen = alignable(rendered[len(title):])
                blocks = SequenceMatcher(None, original, units_seen, autojunk=False).get_matching_blocks()
                mapped_counts = Counter(owner[i] for a, _, n in blocks for i in range(a, a + n))
                pieces = []
                for a, _, n in blocks:
                    if not n:
                        continue
                    seen = Counter(owner[a:a + n])
                    pieces.append({i for i, count in seen.items() if count == sizes[i]})
                found[pid] = (set(i for i, count in mapped_counts.items() if count == sizes[i]), pieces)
                continue
            found[pid] = ({i for piece in pieces for i in piece}, pieces)
        return found

    def metrics(self, arm, view, gold, spans):
        excerpts = self.rendered(arm, view)
        n_tokens = [len(e.ids) for e in self.tokenizer.encode_batch(excerpts, add_special_tokens=False)]
        denom = sum(n_tokens)
        result = {"Evidence_Words": float(sum(len(t.split()) for t in excerpts)),
                  "Evidence_Qwen_Tokens": float(denom)}
        if not gold:
            return result
        result["Gold_Parent_Token_Precision"] = (
            sum(n for p, n in zip(arm["ranking"], n_tokens) if p in gold) / denom if denom else 0.)
        if not spans:
            return result
        shown = self.shown(arm, view, excerpts)
        complete, found, measured = [], [], []
        evidence_words = defaultdict(set)
        for alternatives in spans:
            best, best_n, full = 0., 0, False
            for p, a, b in alternatives:
                weights = self.token_weights(p)
                size = sum(weights[a:b])
                if not size:
                    continue
                visible, pieces = shown.get(p, (set(), ()))
                pos = visible.intersection(range(a, b))
                evidence_words[p].update(pos)
                fraction = sum(weights[i] for i in pos) / size
                if fraction > best or best_n == 0:
                    best, best_n = fraction, size
                full |= any(all(i in piece for i in range(a, b)) for piece in pieces)
            if best_n:
                complete.append(full)
                found.append(best * best_n)
                measured.append(best_n)
        if not measured:
            return result
        result.update(
            Span_Visible_Any=float(any(complete)),
            Span_Visible_All=float(all(complete)),
            Partial_Span_Token_Recall=sum(found) / sum(measured),
            Evidence_Passage_Precision=sum(bool(evidence_words[p]) for p in arm["ranking"]) / len(excerpts),
            Span_Token_Precision=(sum(sum(self.token_weights(p)[i] for i in w)
                                      for p, w in evidence_words.items()) / denom if denom else 0.))
        return result


def interval(draws):
    vals = np.asarray(draws)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return None, None
    return tuple(float(x) for x in np.quantile(vals, [.025, .975]))


def divide(num, den, default=np.nan):
    return np.divide(num, den, out=np.full_like(num, default, dtype=float), where=den != 0)


class Bootstrap:
    def __init__(self, keys, question=False, stratified=False):
        self.keys = tuple(sorted(keys))
        cluster = (lambda k: k) if question else (lambda k: k[:2])
        units = sorted({cluster(k) for k in self.keys})
        slots = {u: i for i, u in enumerate(units)}
        self.index = {k: slots[cluster(k)] for k in self.keys}
        self.n_units = len(units)
        self.unit = "question" if question else "dialogue"
        self.weights = np.zeros((BOOTSTRAPS, len(units)), dtype=float)
        generator = np.random.default_rng(SEED)
        strata = defaultdict(list)
        for i, u in enumerate(units):
            strata[u[0] if stratified else "all"].append(i)
        for ids in strata.values():
            count = len(ids)
            self.weights[:, ids] = generator.multinomial(count, np.full(count, 1 / count), BOOTSTRAPS)

    def sample(self, keys, entries):
        idx = np.array([self.index[k] for k in keys], dtype=int)
        vals = np.asarray(entries, dtype=float)
        if vals.ndim == 1:
            vals = vals[:, None]
        columns = [np.bincount(idx, weights=col, minlength=self.n_units) for col in vals.T]
        return vals.sum(0), self.weights @ np.column_stack(columns)

    def mean(self, values):
        if not values:
            return None, (None, None)
        sums, draws = self.sample(values, [(v, 1) for v in values.values()])
        return float(sums[0] / sums[1]), interval(divide(draws[:, 0], draws[:, 1]))

    def delta(self, left, right):
        pair = {k: left[k] - right[k] for k in left.keys() & right.keys()}
        return len(pair), *self.mean(pair)

    def distribution(self, values):
        keys = sorted(values, key=lambda k: values[k])
        if not keys:
            return np.full(3, np.nan), np.full((BOOTSTRAPS, 3), np.nan)
        vals = np.array([values[k] for k in keys])
        w = self.weights[:, [self.index[k] for k in keys]]
        counts = w.cumsum(1)
        n = counts[:, -1]
        quantiles = []
        for q in (.5, .95):
            pos = (n - 1) * q
            low = counts.shape[1] - (counts > np.floor(pos)[:, None]).sum(1)
            high = counts.shape[1] - (counts > np.ceil(pos)[:, None]).sum(1)
            quantiles.append(np.where(n > 0, vals[low.clip(0, len(keys) - 1)] * (1 - pos % 1) +
                                      vals[high.clip(0, len(keys) - 1)] * (pos % 1), np.nan))
        point = np.r_[vals.mean(), np.quantile(vals, [.5, .95])]
        return point, np.column_stack([divide(w @ vals, n), *quantiles])

    def units(self, keys):
        return len({self.index[k] for k in keys})
