"""scoring.py - Fellegi-Sunter style scoring.

Idea in one paragraph: for every field and every comparison level we measure
  m = P(level | the pair is a true match)
  u = P(level | the pair is NOT a match)
and give that level the weight  w = log2(m / u).
  w > 0  : this level is more common among matches -> evidence FOR a match
  w < 0  : more common among non-matches            -> evidence AGAINST
  w = 0  : equally common                           -> no information
A pair's score is the SUM of its field weights (adding logs = multiplying
likelihood ratios, assuming fields are independent - 'naive Bayes').

Missing values: level 0 always has weight 0, and m,u are estimated only from
pairs where the field is known, so blank fields neither help nor hurt.

positive_only: features whose NEGATIVE weights are clamped to 0. Used for the
registry reference ('optional positive evidence'): a different or absent number
must never push a pair toward rejection.
"""
import math


class FSModel:
    def __init__(self, features, n_levels, positive_only=(), alpha=0.5):
        self.features = features
        self.n_levels = n_levels
        self.positive_only = set(positive_only)
        self.alpha = alpha              # additive smoothing: avoids log(0) for rare levels
        self.weights = [[0.0] * n for n in n_levels]
        self.m = [[0.0] * n for n in n_levels]
        self.u = [[0.0] * n for n in n_levels]
        self.prior_log2 = 0.0

    def fit(self, pos_rows, neg_rows):
        """pos_rows / neg_rows: lists of level tuples for true matches / non-matches."""
        for f, n in enumerate(self.n_levels):
            cp, cn = [0] * n, [0] * n
            for r in pos_rows: cp[r[f]] += 1
            for r in neg_rows: cn[r[f]] += 1
            k = n - 1                                   # number of non-missing levels
            tp, tn = sum(cp[1:]), sum(cn[1:])           # pairs where the field is known
            for l in range(1, n):
                m = (cp[l] + self.alpha) / (tp + self.alpha * k)
                u = (cn[l] + self.alpha) / (tn + self.alpha * k)
                w = math.log2(m / u)
                if self.features[f] in self.positive_only:
                    w = max(w, 0.0)
                self.m[f][l], self.u[f][l], self.weights[f][l] = m, u, w
            self.weights[f][0] = 0.0                    # missing = no evidence
        self.prior_log2 = math.log2(len(pos_rows) / len(neg_rows))
        return self

    def score(self, row):
        s = 0.0
        for ws, level in zip(self.weights, row):
            s += ws[level]
        return s

    def probability(self, score):
        """Posterior P(match) for a score, under the training candidate mix."""
        x = self.prior_log2 + score
        return 1.0 / (1.0 + 2.0 ** (-x)) if x > -60 else 0.0

    def explain(self, row, level_labels):
        """[(feature, level label, weight)] - why a pair got its score."""
        return [(self.features[f], level_labels[self.features[f]][row[f]], self.weights[f][row[f]])
                for f in range(len(row))]

    # ---- persistence: the final model is trained once and shipped as JSON
    def to_dict(self):
        return {"features": list(self.features), "n_levels": list(self.n_levels),
                "positive_only": sorted(self.positive_only), "alpha": self.alpha,
                "weights": self.weights, "m": self.m, "u": self.u,
                "prior_log2": self.prior_log2}

    @classmethod
    def from_dict(cls, d):
        model = cls(tuple(d["features"]), list(d["n_levels"]), d["positive_only"], d["alpha"])
        model.weights, model.m, model.u = d["weights"], d["m"], d["u"]
        model.prior_log2 = d["prior_log2"]
        return model
