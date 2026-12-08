"""Fit the FINAL production model on ALL 2,500 labelled A records and save it.

    python scripts/train_final.py            # writes model/model.json

This runs AFTER the evaluation (scripts/eval_scorer.py), which fitted on the 70%
dev split only and measured the untouched 30% held-out split. Those held-out
numbers are what claims.json reports. The model written here is refit on
dev + held-out together (43% more training pairs), so it has NO untouched data
left: the 'training performance' printed below is optimistic and must not be
quoted as an expected score.

run.sh never trains: it only loads model/model.json (no labels exist for new data).
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import blocking, decision, features, normalize, scoring, split  # noqa: E402
import rapidfuzz  # noqa: E402

D = os.path.join(ROOT, "data")
A = normalize.load_register(os.path.join(D, "register_a.csv"))
B = normalize.load_register(os.path.join(D, "register_b.csv"))
ap = {r.id: i for i, r in enumerate(A)}
bp = {r.id: i for i, r in enumerate(B)}
a_ids, key_pairs = split.read_key(os.path.join(D, "sample_key.csv"))
truth = {(ap[a], bp[b]) for a, b in key_pairs}
sample = sorted(ap[a] for a in a_ids)
assert len(sample) == 2500, "expected all 2,500 labelled A records"

strategies = blocking.build_strategies(use_registry=True)
blocking.build_indexes(B, strategies)
cands, _ = blocking.generate_candidates(A, strategies, a_positions=sample)
rows = [(ai, bi, features.pair_levels(A[ai], B[bi], True)) for ai, cs in cands.items() for bi in sorted(cs)]
pos = [r[2] for r in rows if (r[0], r[1]) in truth]
neg = [r[2] for r in rows if (r[0], r[1]) not in truth]

model = scoring.FSModel(features.FEATURES, features.N_LEVELS, positive_only=("registry",)).fit(pos, neg)
scores = [model.score(r[2]) for r in rows]
labels = [1 if (r[0], r[1]) in truth else 0 for r in rows]
threshold, best_f1 = decision.pick_threshold(scores, labels, len(truth))
pred = sum(1 for s in scores if s >= threshold)
tp = sum(l for s, l in zip(scores, labels) if s >= threshold)
p, r, f = decision.prf(tp, pred, len(truth))

doc = {
    "model": model.to_dict(),
    "threshold": threshold,
    "use_registry": True,
    "meta": {
        "trained_on": "all 2,500 labelled A records of sample_key.csv (dev 70% + held-out 30% together)",
        "labelled_a_records": len(sample),
        "true_pairs": len(truth),
        "training_positives_in_candidates": len(pos),
        "training_negatives": len(neg),
        "threshold_rule": "midpoint of the thresholds whose F1 is within 0.005 of the best F1",
        "rapidfuzz": rapidfuzz.__version__,
        "note": "Refit AFTER evaluation. Expected-score claims come from the dev-only model's "
                "untouched held-out evaluation (reports/stage3_eval_output.txt), not from this fit.",
    },
}
os.makedirs(os.path.join(ROOT, "model"), exist_ok=True)
with open(os.path.join(ROOT, "model", "model.json"), "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=1, sort_keys=True)
print("A records used: %d | true pairs: %d | training pairs: %d positive + %d negative" % (
    len(sample), len(truth), len(pos), len(neg)))
print("threshold %.4f" % threshold)
print("TRAINING-SET performance (optimistic, NOT an expected score): P %.4f R %.4f F1 %.4f" % (p, r, f))
