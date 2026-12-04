"""Scale-normalized change-point mixing with un-squashed BM25 likelihoods."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import re

import numpy as np
from scipy import sparse
from scipy.special import expit, xlogy

from multidoc_eval import tokens


K_RET = 200
RHO = 0.75
RESET_AT = 0.75
EPS = 1e-12
CLEAR_AT = 1e-6


REFUSAL = re.compile(
    r"(?:(?:do|does) not provide|(?:do not|don't) have) enough information"
    r"|not enough information|cannot answer based on|insufficient information",
    re.I,
)


def is_refusal(text):
    return not text.strip() or bool(REFUSAL.search(text))


def top_k(scores, k=5, positive=False):
    """Rank by score with ascending passage position as the tie break."""
    if k <= 0:
        return np.empty(0, dtype=int)
    if k < len(scores):
        cutoff = np.partition(scores, len(scores) - k)[-k]
        ids = np.flatnonzero(scores >= cutoff)
    else:
        ids = np.arange(len(scores))
    if positive:
        ids = ids[scores[ids] > 0]
    return ids[np.argsort(-scores[ids], kind="stable")[:k]]


def softmax(logits):
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def concentration(probability):
    if len(probability) <= 1:
        return float(bool(len(probability)))
    return min(1.0, max(0.0, float(1 + xlogy(probability, probability).sum() / math.log(len(probability)))))


@dataclass(frozen=True)
class ScaleConfig:
    beta0: float = 1.2
    theta0: float = 0.0
    w_out: float = 8.0
    w_in: float = 2.0
    w_nov: float = 2.0

    def __post_init__(self):
        if not all(map(math.isfinite, (self.beta0, self.theta0, self.w_out, self.w_in, self.w_nov))):
            raise ValueError("The five coefficients must be finite")
        if self.beta0 <= 0 or min(self.w_out, self.w_in, self.w_nov) < 0:
            raise ValueError("Temperature must be positive and evidence weights nonnegative")


@dataclass(frozen=True)
class RawQuery:
    raw: np.ndarray
    length_corrected: np.ndarray
    weights: dict
    active: np.ndarray
    doc_max: np.ndarray
    strongest_docs: np.ndarray


@dataclass(frozen=True)
class Posterior:
    query: RawQuery
    probability: np.ndarray
    switched: np.ndarray
    stayed: np.ndarray | None
    stay_prior: np.ndarray | None
    p_switch: float
    p_switch_raw: float
    g_raw: float
    e_out: float
    e_in: float
    novel: float

    def rank(self, k=5):
        # With no stay contribution, match the positive-score BM25 entry point,
        # including zero-match queries and ties in raw scores.
        if self.p_switch == 1.0:
            return self.query.active[self.query.raw[self.query.active] > 0][:max(0, k)]
        return top_k(self.probability, k, positive=True)


class ScaleIndex:
    """Passage statistics and the stochastic B-CAR transition operators.

    The upstream BM25 index supplies postings and document positions. Semantic
    graph construction bounds the size of its intermediate sparse product.
    """

    def __init__(self, bm25):
        self.passages = bm25.passages
        self.n = len(self.passages)
        if self.n == 0:
            raise ValueError("At least one passage is required")
        keys = [(p["domain"], p["doc_id"]) for p in self.passages]
        documents = {key: i for i, key in enumerate(dict.fromkeys(keys))}
        self.doc = np.array([documents[key] for key in keys])
        self.n_docs = len(documents)
        self.doc_size = np.bincount(self.doc)[self.doc]
        self.spread = np.sqrt(self.doc_size / self.doc_size.max())
        self.idf = bm25.idf
        self.postings = {}
        normalizers = np.asarray(bm25.normalizers)
        for term, postings in bm25.inverted.items():
            positions, counts = np.asarray(postings).T
            self.postings[term] = positions, counts, counts + normalizers[positions]
        self.scale = 2 * math.log1p(self.n)
        self.novel_smoothing = 4 * float(np.median(list(self.idf.values()))) if self.idf else 0.0
        self.doc_terms = [set() for _ in range(self.n_docs)]
        self.terms = []
        for position, passage in enumerate(self.passages):
            counts = Counter(tokens(passage["title"]) * 2 + tokens(passage["text"]))
            self.terms.append(counts)
            self.doc_terms[self.doc[position]].update(counts)
        self.semantic = self._semantic_graph()
        self.sequential = self._sequential_graph()
        # Bound dense lexical caching by corpus size as well as query count.
        self.query = lru_cache(maxsize=max(1, min(16000, (320 << 20) // (16 * self.n + 1600))))(self._query)
        self.text_evidence = lru_cache(maxsize=max(1, min(5000, (160 << 20) // (8 * self.n))))(
            self._text_evidence)
        self.raw_evidence = lru_cache(maxsize=16000)(self._raw_evidence)

    def _semantic_graph(self):
        vocabulary = {term: i for i, term in enumerate(self.idf)}
        rows, cols, weights = [], [], []
        for i, counts in enumerate(self.terms):
            terms = sorted(counts, key=lambda t: (-counts[t] * self.idf[t], vocabulary[t]))[:30]
            rows.extend([i] * len(terms))
            cols.extend(vocabulary[t] for t in terms)
            weights.extend(counts[t] * self.idf[t] for t in terms)
        feedback = sparse.csr_matrix((weights, (rows, cols)), shape=(self.n, len(vocabulary)))
        rows, cols, weights = [], [], []
        for term, (positions, counts, denominators) in self.postings.items():
            weights_for_term = counts / denominators
            rows.extend([vocabulary[term]] * len(positions))
            cols.extend(positions)
            weights.extend(weights_for_term / weights_for_term.sum())
        inverted = sparse.csr_matrix((weights, (rows, cols)), shape=(len(vocabulary), self.n))
        rows, cols, weights = [], [], []
        batch = max(1, min(128, 1_000_000 // self.n))
        for start in range(0, self.n, batch):
            expanded = feedback[start:start + batch] @ inverted
            for offset in range(expanded.shape[0]):
                source = start + offset
                lo, hi = expanded.indptr[offset:offset + 2]
                if lo == hi:
                    destinations, values = [source], np.ones(1)
                else:
                    ids, scores = expanded.indices[lo:hi], expanded.data[lo:hi]
                    cutoff = np.partition(scores, -15)[-15] if len(scores) > 15 else scores.min()
                    eligible = np.flatnonzero(scores >= cutoff)
                    order = eligible[np.lexsort((ids[eligible], -scores[eligible]))[:15]]
                    destinations, values = ids[order], scores[order]
                rows.extend(destinations)
                cols.extend([source] * len(destinations))
                weights.extend(values / values.sum())
        return sparse.csr_matrix((weights, (rows, cols)), shape=(self.n, self.n))

    def _sequential_graph(self):
        positions = np.arange(self.n)
        rows, cols, weights = [], [], []
        for offset in (0, -1, 1, -2, 2):
            source = positions[(positions + offset >= 0) & (positions + offset < self.n)]
            source = source[self.doc[source] == self.doc[source + offset]]
            rows.extend(source + offset)
            cols.extend(source)
            weights.extend([0.5 ** abs(offset)] * len(source))
        graph = sparse.csr_matrix((weights, (rows, cols)), shape=(self.n, self.n))
        return (graph @ sparse.diags(1 / np.asarray(graph.sum(axis=0)).ravel())).tocsr()

    def _query(self, text):
        raw = np.zeros(self.n)
        weights = {}
        for term, count in Counter(tokens(text)).items():
            if term in self.postings:
                ids, frequencies, denominators = self.postings[term]
                weight = self.idf[term] * (1 + math.log(count))
                raw[ids] += weight * frequencies * 2.2 / denominators
                weights[term] = weight
        correction = math.sqrt(sum(w * w for w in weights.values())) / sum(weights.values()) if weights else 1.0
        doc_max = np.zeros(self.n_docs)
        np.maximum.at(doc_max, self.doc, raw)
        return RawQuery(raw, raw * correction, weights, top_k(raw, K_RET), doc_max, top_k(doc_max, 2))

    def _text_evidence(self, question, answer, beta0, text_observation):
        q, a = self.query(question), self.query(answer)
        query_weight = {"equal": 1.0, "answer_led": 0.5, "answer_only": 0.0}[text_observation]
        observation = softmax(beta0 * (a.length_corrected + query_weight * q.length_corrected))
        return observation, concentration(observation), float(a.raw[a.active[0]]) / self.scale

    def _raw_evidence(self, text, beta0):
        query = self.query(text)
        probabilities = softmax(beta0 * query.length_corrected[query.active])
        peak = float(query.raw[query.active[0]]) / self.scale
        return probabilities, peak, concentration(probabilities)

    def transition(self, belief, a_seq):
        mass = np.bincount(self.doc, weights=belief, minlength=self.n_docs)
        document = mass[self.doc] / self.doc_size * self.spread + (1 - self.spread) * belief
        local = (1 - a_seq) * (self.semantic @ belief)
        if a_seq:
            local += a_seq * (self.sequential @ belief)
        return 0.55 * document + 0.45 * local

    def anchor_evidence(self, query, anchor):
        inside = query.doc_max[anchor]
        outside = next((query.doc_max[d] for d in query.strongest_docs if d != anchor), 0.0)
        novel = sum(w for t, w in query.weights.items() if t not in self.doc_terms[anchor])
        total = sum(query.weights.values()) + self.novel_smoothing
        return math.log((1 + outside) / self.scale), math.log((1 + inside) / self.scale), novel / total if total else 0.0

def kalman_update(belief, confidence, observation, gain, rho=RHO):
    """Update two sufficient statistics using the same old-state mass."""
    if observation is None:
        gain = 0.0
    old = (1 - gain) * rho * confidence if belief is not None else 0.0
    confidence = gain + old
    if confidence < CLEAR_AT:
        return None, 0.0
    if gain == 0:
        return belief, confidence
    if old == 0:
        return observation, confidence
    return (gain * observation + old * belief) / max(confidence, EPS), confidence


def branches(likelihood, active, stay_prior, p_switch, raw_probabilities=None):
    switched = np.zeros_like(likelihood)
    switched[active] = softmax(likelihood[active]) if raw_probabilities is None else raw_probabilities
    if stay_prior is None:
        return switched, switched, None
    support = stay_prior > 0
    stayed = np.zeros_like(likelihood)
    stayed[support] = softmax(np.log(stay_prior[support] + EPS) + likelihood[support])
    return (1 - p_switch) * stayed + p_switch * switched, switched, stayed


class BCARScale:
    """One causal history state per dialogue, with a corpus index shared across dialogues."""

    def __init__(self, index, config=ScaleConfig(), *, a_seq=0.75, discount_switch=True,
                 reset_policy="coupled", gain_curve="linear", text_gain_curve="linear", confidence_map="identity",
                 text_observation="equal"):
        if not 0 <= a_seq <= 1 or reset_policy not in ("coupled", "evidence"):
            raise ValueError("Invalid transition weight or fast discount policy")
        if confidence_map not in ("identity", "root"):
            raise ValueError(confidence_map)
        self.index = index
        self.config = config
        self.a_seq = a_seq
        self.discount_switch = discount_switch
        self.reset_policy = reset_policy
        self.gain_curve = gain_curve
        self.text_gain_curve = text_gain_curve
        self.confidence_map = confidence_map
        self.text_observation = text_observation
        self.belief = None
        self.confidence = 0.0
        self.resets = 0

    @classmethod
    def from_profile(cls, index, profile, *, a_seq=None):
        """Build a dialogue state from a frozen profile, optionally disabling adjacency."""
        options = dict(profile["options"])
        if a_seq is not None:
            options["a_seq"] = a_seq
        return cls(index, ScaleConfig(**profile["config"]), **options)

    def retrieve(self, question):
        cfg = self.config
        query = self.index.query(question)
        likelihood = cfg.beta0 * query.length_corrected
        prior, p_switch, p_raw, novel = None, 1.0, 1.0, 0.0
        e_out = math.log((1 + query.raw[query.active[0]]) / self.index.scale)
        e_in = -math.log(self.index.scale)
        if self.belief is not None:
            anchor = np.bincount(self.index.doc, weights=self.belief, minlength=self.index.n_docs).argmax()
            e_out, e_in, novel = self.index.anchor_evidence(query, anchor)
            p_raw = float(expit(cfg.theta0 + cfg.w_out * e_out - cfg.w_in * e_in + cfg.w_nov * novel))
            gamma_bar = math.sqrt(self.confidence) if self.confidence_map == "root" else self.confidence
            p_switch = 1 - (1 - p_raw) * gamma_bar
            prior = self.index.transition(self.belief, self.a_seq)
        raw_probabilities, peak, sharpness = self.index.raw_evidence(question, cfg.beta0)
        prob, switched, stayed = branches(likelihood, query.active, prior, p_switch, raw_probabilities)
        if self.gain_curve == "linear":
            g_raw = min(1, peak) * sharpness
        elif self.gain_curve == "joint":
            g_raw = min(1, peak * sharpness)
        elif self.gain_curve == "quadratic":
            g_raw = min(1, peak * peak * sharpness)
        elif self.gain_curve == "root":
            g_raw = min(1, peak) * math.sqrt(sharpness)
        else:
            raise ValueError(self.gain_curve)
        return Posterior(query, prob, switched, stayed, prior, p_switch, p_raw, g_raw, e_out, e_in, novel)

    def _update(self, result, observation, gain):
        confidence = self.confidence
        switch = result.p_switch if self.reset_policy == "coupled" else result.p_switch_raw
        if self.discount_switch and confidence and switch >= RESET_AT:
            confidence *= 1 - result.p_switch
            self.resets += 1
        self.belief, self.confidence = kalman_update(self.belief, confidence, observation, gain)
        return gain

    def observe_text(self, result, question, answer, *, refused=False):
        if refused or is_refusal(answer):
            return self._update(result, None, 0.0)
        observation, sharpness, peak = self.index.text_evidence(question, answer, self.config.beta0, self.text_observation)
        if self.text_gain_curve == "linear":
            gain = sharpness * min(1, peak)
        elif self.text_gain_curve == "joint":
            gain = min(1, sharpness * peak)
        elif self.text_gain_curve == "exp":
            gain = sharpness * -math.expm1(-peak)
        else:
            raise ValueError(self.text_gain_curve)
        return self._update(result, observation, gain)

    def observe_retrieved(self, result, source):
        """Both observations use only the raw-query gain, including after a rewrite."""
        if source == "raw":
            observation = result.switched
        elif source == "posterior_top5":
            positions = result.rank()
            observation = np.zeros_like(result.probability)
            mass = result.probability[positions]
            if not len(mass):
                return self._update(result, None, 0.0)
            observation[positions] = mass / mass.sum()
        else:
            raise ValueError(source)
        return self._update(result, observation, result.g_raw)
