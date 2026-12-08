"""decision.py - turn scores into yes/no decisions, and measure them.

Kept separate from scoring so the threshold policy can change without touching
the model. We do NOT force one-to-one matching: the key shows some A records
legitimately match 2-3 B records (duplicates), so every pair at or above the
threshold is accepted.
"""


def prf(tp, n_pred, n_true):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def sweep(scores, labels, n_true):
    """For every possible threshold: (threshold, precision, recall, f1).
    n_true counts ALL true pairs of the evaluated A records, including those
    blocking never produced - those are unrecoverable recall."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    out, tp = [], 0
    for k, i in enumerate(order, 1):
        tp += labels[i]
        if k < len(order) and scores[order[k]] == scores[i]:
            continue                      # only cut between distinct scores
        p, r, f = prf(tp, k, n_true)
        out.append((scores[i], p, r, f))
    return out


def pick_threshold(scores, labels, n_true, plateau=0.005):
    """Choose a threshold on DEV data without chasing the single F1 maximum.
    All thresholds whose F1 is within `plateau` of the best form a flat region;
    we return the middle of that region (in score units). Flat-region centers
    generalise better than knife-edge maxima."""
    curve = sweep(scores, labels, n_true)
    best = max(f for _, _, _, f in curve)
    good = [t for t, _, _, f in curve if f >= best - plateau]
    return (min(good) + max(good)) / 2.0, best


def decide(pair_scores, threshold):
    """pair_scores: iterable of (a_pos, b_pos, score) -> pairs with score >= threshold."""
    return [(a, b) for a, b, s in pair_scores if s >= threshold]


def metrics(pred, truth):
    """pred, truth: sets of (a, b). Returns (precision, recall, f1, tp)."""
    tp = len(pred & truth)
    return prf(tp, len(pred), len(truth)) + (tp,)
