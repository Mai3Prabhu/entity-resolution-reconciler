"""matcher.py - score candidate pairs fast, with a LOSSLESS pruning step.

Observation: the name comparison is the expensive part of feature extraction, but
its weight can never exceed `max_name = max(model.weights[name feature])`.
So for a pair:
    best possible score = (sum of the 5 cheap-field weights) + max_name
If that is already below the decision threshold, the pair can never be accepted,
whatever its name looks like - we skip the name comparison. This changes NO
decision (verified by comparing accepted pairs with and without pruning); it only
saves time. Most candidates are pruned because some known field strongly disagrees.
"""
import time

import features


def match_pairs(A, B, candidates, model, threshold, use_registry=True, timers=None):
    """candidates: {a_pos: iterable of b_pos}. Returns [(a_pos, b_pos, score)] with
    score >= threshold. `timers` (dict) accumulates seconds for the phases:
    'cheap' (cheap fields + pruning), 'name' (name features on survivors),
    'score' (summing weights)."""
    w = model.weights
    max_name = max(w[0])
    cheap_levels, name_level = features.cheap_levels, features._name_level
    clock = time.perf_counter
    out = []
    n_total = n_survive = 0
    t_cheap = t_name = t_score = 0.0
    for ai, cs in candidates.items():
        a = A[ai]
        t0 = clock()
        survivors = []
        for bi in cs:
            lv = cheap_levels(a, B[bi], use_registry)
            ub = max_name + w[1][lv[0]] + w[2][lv[1]] + w[3][lv[2]] + w[4][lv[3]] + w[5][lv[4]]
            if ub >= threshold:
                survivors.append((bi, lv))
        t1 = clock()
        named = [(bi, name_level(a, B[bi]), lv) for bi, lv in survivors]
        t2 = clock()
        for bi, nl, lv in named:
            s = (w[0][nl] + w[1][lv[0]] + w[2][lv[1]] + w[3][lv[2]] + w[4][lv[3]] + w[5][lv[4]])
            if s >= threshold:
                out.append((ai, bi, s))
        t3 = clock()
        t_cheap += t1 - t0; t_name += t2 - t1; t_score += t3 - t2
        n_total += len(cs); n_survive += len(survivors)
    if timers is not None:
        for k, v in (("cheap", t_cheap), ("name", t_name), ("score", t_score),
                     ("pairs", n_total), ("survivors", n_survive)):
            timers[k] = timers.get(k, 0) + v
    return out
