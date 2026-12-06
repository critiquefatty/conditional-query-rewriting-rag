"""Frozen retriever adapters for the dev64 state-feedback screen."""
from dataclasses import dataclass, replace
from math import log, sqrt

import numpy as np
from scipy.special import expit

from dense_model import C_REF, DensePosterior
from history_bm25.model import K_RET, Posterior, branches, softmax, top_k


@dataclass(frozen=True)
class Transition:
    doc_weight: float
    lex_seq: float
    dense_seq: float
    logit_shift: float


def dense_retrieve_detailed(sem, q, transition=None, state_cosine=None):
    """Expose the DenseV42 branches while preserving its default arithmetic."""
    index, cfg = sem.index, sem.config
    query = index.query(q)
    raw, gain = index.raw_support(q, cfg.beta_cos)
    fresh = query
    if state_cosine is not None:
        cosine = query.cosine + state_cosine
        active = top_k(cosine, K_RET)
        doc_max = np.maximum.reduceat(cosine, index.doc_starts)
        best, second = top_k(doc_max, 2)
        fresh = replace(query, cosine=cosine, active=active, doc_max=doc_max,
                        peak_doc=best, runner_up=doc_max[second], peak=float(cosine[active[0]]))
        raw = softmax(cfg.beta_cos * cosine[active])
    inside, outside = None, fresh.peak
    p_raw = p_switch = 1.0
    prior = None
    if sem.belief is not None:
        mass = np.bincount(index.doc, weights=sem.belief, minlength=index.n_docs)
        anchor = mass.argmax()
        inside = fresh.doc_max[anchor]
        outside = fresh.runner_up if anchor == fresh.peak_doc else fresh.peak
        log_odds = cfg.theta0 + cfg.w_out * (outside - C_REF) - cfg.w_in * (inside - C_REF)
        if transition is not None:
            log_odds += transition.logit_shift
            prior = (transition.doc_weight * mass[index.doc] / index.doc_size
                     + transition.dense_seq * (index.sequential @ sem.belief)
                     + (1 - transition.doc_weight - transition.dense_seq) * (index.semantic @ sem.belief))
        else:
            prior = index.transition(sem.belief, mass, cfg.sequential)
        p_raw = float(expit(log_odds))
        p_switch = 1 - (1 - p_raw) * sqrt(sem.confidence)
    if state_cosine is None:
        prob, switched, stayed = branches(cfg.beta_cos * query.cosine, query.active, prior, p_switch, raw)
    else:
        # Inject the native vector into the fresh likelihood and gate evidence.
        # The historical likelihood and raw-query Kalman gain remain frozen.
        _, switched, _ = branches(cfg.beta_cos * fresh.cosine, fresh.active, None, 1., raw)
        _, _, stayed = branches(cfg.beta_cos * query.cosine, query.active, prior, p_switch)
        prob = switched if stayed is None else (1 - p_switch) * stayed + p_switch * switched
    result = DensePosterior(query, prob, prior, inside, float(outside), p_raw, p_switch, gain)
    return result, switched, stayed


def lexical_retrieve(lex, q, transition=None, state_score=None):
    original = lex.retrieve(q)
    if transition is None and state_score is None:
        return original
    index, cfg, query = lex.index, lex.config, original.query
    if state_score is not None:
        adjusted = query.length_corrected + state_score
        active = top_k(adjusted, K_RET)
        _, switched, _ = branches(cfg.beta0 * adjusted, active, None, 1.)
        stayed = original.stayed
        prob = switched if stayed is None else (1 - original.p_switch) * stayed + original.p_switch * switched
        return replace(original, probability=prob, switched=switched)

    if lex.belief is None:
        return original
    belief = lex.belief
    mass = np.bincount(index.doc, weights=belief, minlength=index.n_docs)
    document = mass[index.doc] / index.doc_size * index.spread + (1 - index.spread) * belief
    local = ((1 - transition.lex_seq) * (index.semantic @ belief)
             + transition.lex_seq * (index.sequential @ belief))
    prior = transition.doc_weight * document + (1 - transition.doc_weight) * local
    log_odds = (cfg.theta0 + cfg.w_out * original.e_out - cfg.w_in * original.e_in
                + cfg.w_nov * original.novel + transition.logit_shift)
    p_raw = float(expit(log_odds))
    confidence = sqrt(lex.confidence) if lex.confidence_map == "root" else lex.confidence
    p_switch = 1 - (1 - p_raw) * confidence
    raw, _, _ = index.raw_evidence(q, cfg.beta0)
    prob, switched, stayed = branches(cfg.beta0 * query.length_corrected, query.active, prior, p_switch, raw)
    return Posterior(query, prob, switched, stayed, prior, p_switch, p_raw, original.g_raw,
                     original.e_out, original.e_in, original.novel)


def check_dense(b, sem, q):
    reference = sem.retrieve(q)
    for attribute in ("probability", "stay_prior", "inside", "outside", "p_switch_raw", "p_switch", "gain"):
        result, expected = getattr(b, attribute), getattr(reference, attribute)
        assert (result is None and expected is None) or (
            result is not None and expected is not None and
            np.allclose(result, expected, atol=1e-12, rtol=0)), (q, attribute)
    assert np.array_equal(b.rank(), reference.rank()), q
    return float(np.max(np.abs(b.probability - reference.probability)))


def standard_update(lex, sem, a, b, profile, native_lex=False):
    if native_lex and a.p_switch == 1.:
        # Posterior.rank's raw shortcut only applies to an unmodified fresh branch.
        positions = top_k(a.probability, 5, positive=True)
        o = np.zeros_like(a.probability)
        o[positions] = a.probability[positions] / a.probability[positions].sum()
        lex._update(a, o, a.g_raw)
    else:
        lex.observe_retrieved(a, profile["source"])
    sem.observe_retrieved(b, b.rank())


def update_calibrated(lex, sem, a, b, fresh_d, stay_d, pool, posterior, alpha, docs, refused):
    probs = (a.probability, b.probability)
    fresh = (a.switched, fresh_d)
    stayed = (a.stayed, stay_d)
    states = (lex, sem)
    expectation = [float(posterior @ p[pool]) for p in probs]
    align = [value / (p[pool].sum() + 1e-12) for value, p in zip(expectation, probs)]
    ratios = []
    for s, f in zip(stayed, fresh):
        history = float(posterior @ s[pool]) if s is not None else None
        ratios.append(history / (history + posterior @ f[pool] + 1e-12) if history is not None else .5)
    telemetry = dict(r_L_hist=float(ratios[0]), r_D_hist=float(ratios[1]), frozen=refused,
                     repaired_L=False, repaired_D=False, stale_L=False, stale_D=False,
                     gain_L=0., gain_D=0.)
    if refused:
        return alpha, telemetry

    own = [top_k(p, 5) for p in probs]
    winner = pool[posterior.argmax()]
    disagreement = docs[own[0][0]] != docs[own[1][0]]
    weights = np.zeros_like(probs[0])
    weights[pool] = posterior
    gains = [a.g_raw, b.gain]
    for i, channel in enumerate(("L", "D")):
        stale = stayed[i] is not None and ratios[i] < .35
        if stale:
            states[i].confidence *= .35
        base, ids, strength = (fresh[i], top_k(fresh[i], 5), 1.5) if stale else (probs[i], own[i], 1.)
        observation = np.zeros_like(base)
        observation[ids] = base[ids] * (1 + strength * weights[ids])
        observation /= observation.sum()
        repair = bool(disagreement and posterior.max() >= .45 and winner not in own[i] and winner in own[1-i])
        if repair:
            observation *= .70
            observation[winner] += .30
        gain = float(min(1., gains[i] * np.clip(.5 + align[i] / max(*align, 1e-6), .5, 1.25)))
        if i == 0:
            lex._update(a, observation, gain)
        else:
            sem.update(replace(b, gain=gain), observation)
        telemetry.update({f"stale_{channel}": bool(stale), f"repaired_{channel}": repair, f"gain_{channel}": gain})
    assert not (telemetry["repaired_L"] and telemetry["repaired_D"])
    log_alpha = .85 * log(alpha / (1 - alpha)) + .15 * log(.65 / .35)
    log_alpha += .25 * (log(expectation[1] + 1e-6) - log(expectation[0] + 1e-6))
    return float(np.clip(expit(log_alpha), .35, .85)), telemetry
