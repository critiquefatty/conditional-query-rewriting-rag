"""Frozen BGE-small passage-state inference on MultiDoc2Dial."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy import sparse
from scipy.special import expit

from history_bm25.model import (K_RET, RESET_AT, branches, concentration, is_refusal,
                                kalman_update, softmax, top_k)

C_REF, C_FLOOR, C_CEIL = 0.625, 0.60, 0.80
OBSERVATION_BETA = 40.0
SEMANTIC_NEIGHBORS = 15
SEMANTIC_TEMPERATURE = 0.02

def normalize_columns(operator):
    column_mass = np.asarray(operator.sum(axis=0)).ravel()
    return (operator @ sparse.diags(1 / column_mass)).tocsr()


def sequence_graph(doc):
    n = len(doc)
    positions = np.arange(n)
    rows, cols, weights = [], [], []
    for offset in (0, -1, 1, -2, 2):
        sources = positions[(positions + offset >= 0) & (positions + offset < n)]
        destinations = sources + offset
        same = doc[sources] == doc[destinations]
        rows.extend(destinations[same])
        cols.extend(sources[same])
        weights.extend([0.5 ** abs(offset)] * int(same.sum()))
    return normalize_columns(sparse.csr_matrix((weights, (rows, cols)), shape=(n, n)))


def semantic_graph(passages):
    n = len(passages)
    rows, cols, weights = [], [], []
    for offset in range(0, n, 128):
        block = passages[offset:offset + 128] @ passages.T
        for source, scores in enumerate(block, offset):
            scores[source] = -np.inf
            nearest = top_k(scores, SEMANTIC_NEIGHBORS)
            rows.extend(nearest)
            cols.extend([source] * len(nearest))
            weights.extend(softmax(scores[nearest].astype(np.float64) / SEMANTIC_TEMPERATURE))
    return sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))


@dataclass(frozen=True)
class DenseConfig:
    beta_cos: float = 40.0
    theta0: float = -2.5
    w_out: float = 36.0
    w_in: float = 12.0
    rho: float = 0.75
    sequential: bool = True
    fast_discount: bool = False


@dataclass(frozen=True)
class RawCosine:
    cosine: np.ndarray
    active: np.ndarray
    doc_max: np.ndarray
    peak_doc: int
    runner_up: float
    peak: float


class DenseIndex:
    def __init__(self, history, scores):
        self.scores = scores
        self.doc = history.doc
        self.n_docs = history.n_docs
        self.doc_starts = np.r_[0, np.flatnonzero(np.diff(self.doc)) + 1]
        if not np.array_equal(self.doc[self.doc_starts], np.arange(self.n_docs)):
            raise ValueError("Dense document slices require contiguous passages in document order")
        self.doc_size = np.bincount(self.doc)[self.doc]
        self.semantic = semantic_graph(scores.passages)
        self.sequential = sequence_graph(self.doc)

    @lru_cache(maxsize=7500)
    def query(self, text):
        cosine = self.scores.raw(text).astype(np.float64)
        active = top_k(cosine, K_RET)
        doc_max = np.maximum.reduceat(cosine, self.doc_starts)
        best, second = top_k(doc_max, 2)
        return RawCosine(cosine, active, doc_max, best, doc_max[second], float(cosine[active[0]]))

    @lru_cache(maxsize=30000)
    def raw_support(self, text, beta_cos):
        query = self.query(text)
        probabilities = softmax(beta_cos * query.cosine[query.active])
        absolute_strength = min(1., max(0., (query.peak - C_FLOOR) / (C_CEIL - C_FLOOR)))
        return probabilities, absolute_strength * concentration(probabilities)

    @lru_cache(maxsize=4600)
    def text_observation(self, question, answer):
        if is_refusal(answer):
            return None
        return softmax(OBSERVATION_BETA * (self.query(question).cosine + self.scores.raw(answer)))

    def transition(self, belief, doc_mass, sequential):
        document = doc_mass[self.doc] / self.doc_size
        semantic = self.semantic @ belief
        if sequential:
            return .55 * document + .34 * (self.sequential @ belief) + .11 * semantic
        return .55 * document + .45 * semantic


@dataclass(frozen=True)
class DensePosterior:
    query: RawCosine
    probability: np.ndarray
    stay_prior: np.ndarray | None
    inside: float | None
    outside: float
    p_switch_raw: float
    p_switch: float
    gain: float

    def rank(self, k=5):
        return top_k(self.probability, k, positive=True)


class DenseV42:
    def __init__(self, index, config):
        self.index = index
        self.config = config
        self.belief = None
        self.confidence = 0.0

    def retrieve(self, question):
        index, cfg = self.index, self.config
        query = index.query(question)
        raw, gain = index.raw_support(question, cfg.beta_cos)
        inside, outside = None, query.peak
        p_raw = p_switch = 1.0
        prior = None
        if self.belief is not None:
            mass = np.bincount(index.doc, weights=self.belief, minlength=index.n_docs)
            anchor = mass.argmax()
            inside = query.doc_max[anchor]
            outside = query.runner_up if anchor == query.peak_doc else query.peak
            p_raw = float(expit(cfg.theta0 + cfg.w_out * (outside - C_REF) - cfg.w_in * (inside - C_REF)))
            p_switch = 1 - (1 - p_raw) * math.sqrt(self.confidence)
            prior = index.transition(self.belief, mass, cfg.sequential)
        posterior, _, _ = branches(cfg.beta_cos * query.cosine, query.active, prior, p_switch, raw)
        return DensePosterior(query, posterior, prior, inside, float(outside), p_raw, p_switch, gain)

    def update(self, prediction, observation):
        confidence = self.confidence
        if self.config.fast_discount and confidence and prediction.p_switch >= RESET_AT:
            confidence *= 1 - prediction.p_switch
        self.belief, self.confidence = kalman_update(
            self.belief, confidence, observation, prediction.gain, self.config.rho)

    def observe_retrieved(self, prediction, ranking):
        observation = np.zeros_like(prediction.probability)
        masses = prediction.probability[ranking]
        observation[ranking] = masses / masses.sum()
        self.update(prediction, observation)
