"""
Split-conformal prediction for binary (Real / Fake) classification.

Standard (MAPIE-equivalent) *Mondrian* / class-conditional conformal
prediction using the LAC score  s(x, y) = 1 - p_y(x):

  1. Fit the classifier on a proper training set.
  2. On a held-out calibration set, compute s_i = 1 - p_{y_i}(x_i), separately
     per true class (Mondrian), and take the finite-sample quantile
         qhat_c = quantile_{ceil((n_c+1)(1-alpha)) / n_c}  of  {s_i : y_i=c}
  3. For a new image, the prediction set is
         C(x) = { c : p_c(x) >= 1 - qhat_c }
     which guarantees  P(Y in C(X)) >= 1 - alpha  per class, marginally over
     calibration + test draw, under exchangeability alone - no distributional
     assumptions on the model.

For a forensic triage tool the three possible outputs are exactly what we
want:
  {FAKE}          -> confident synthetic/manipulated
  {REAL}          -> confident authentic
  {REAL, FAKE}    -> UNCERTAIN: do not guess, route to a human analyst
  {}              -> (rare) model rejects both; treat as uncertain/review

This ~70-line implementation is deliberately dependency-free (numpy only) so
the guarantee is auditable; MAPIE's MapieClassifier(method="mondrian") gives
the same construction. Everything here is unit-tested in tests_smoke.py.

Labels: 0 = REAL, 1 = FAKE.  Probabilities are shaped (n, 2) = [p_real, p_fake].
"""
import numpy as np

LABELS = {0: "REAL", 1: "FAKE"}


def _finite_sample_quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th order statistic, as in conformal theory."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = int(np.ceil((n + 1) * (1 - alpha)))
    level = min(max(level, 1), n)
    return float(np.sort(scores)[level - 1])


class MondrianConformal:
    """Class-conditional (Mondrian) split-conformal wrapper around probs."""

    def __init__(self, alpha=0.10):
        self.alpha = float(alpha)          # miscoverage rate; coverage = 1-alpha
        self.qhat = {0: 1.0, 1: 1.0}       # per-class nonconformity quantiles
        self.thresholds = {0: 0.0, 1: 0.0} # p_y >= threshold  <=>  included

    # -- calibration ---------------------------------------------------------
    def fit(self, probs, y):
        probs = np.asarray(probs, dtype=float)
        y = np.asarray(y, dtype=int)
        for c in (0, 1):
            sel = y == c
            if sel.sum() == 0:
                continue
            scores = 1.0 - probs[sel, c]
            q = _finite_sample_quantile(scores, self.alpha)
            self.qhat[c] = q
            self.thresholds[c] = 1.0 - q
        return self

    # -- prediction ----------------------------------------------------------
    def predict_sets(self, probs):
        """Return list of sets of labels, e.g. [{1}, {0,1}, {0}]."""
        probs = np.asarray(probs, dtype=float)
        if probs.ndim == 1:
            probs = probs[None, :]
        out = []
        for p in probs:
            s = {c for c in (0, 1) if p[c] >= self.thresholds[c]}
            out.append(s)
        return out

    def predict_one(self, prob_fake):
        """prob_fake scalar in [0,1] -> dict describing the set + verdict."""
        p = np.array([[1.0 - prob_fake, prob_fake]])
        s = self.predict_sets(p)[0]
        names = sorted(LABELS[c] for c in s)
        if s == {1}:
            verdict, action = "FAKE", "confident"
        elif s == {0}:
            verdict, action = "REAL", "confident"
        elif s == {0, 1}:
            verdict, action = "UNCERTAIN", "human_review"
        else:  # empty set: model rejects both classes
            verdict, action = ("FAKE" if prob_fake >= 0.5 else "REAL"), "human_review"
        return {
            "set": names,
            "verdict": verdict,
            "action": action,
            "thresholds": {LABELS[c]: round(float(self.thresholds[c]), 4) for c in (0, 1)},
            "alpha": self.alpha,
            "coverage_target": 1.0 - self.alpha,
        }

    def to_dict(self):
        return {"alpha": self.alpha, "qhat": self.qhat,
                "thresholds": self.thresholds}

    @classmethod
    def from_dict(cls, d):
        obj = cls(alpha=d["alpha"])
        obj.qhat = {int(k): float(v) for k, v in d["qhat"].items()}
        obj.thresholds = {int(k): float(v) for k, v in d["thresholds"].items()}
        return obj


def evaluate_sets(sets, y):
    """Coverage / set-size / review-rate diagnostics on labelled data."""
    y = list(y)
    n = len(y)
    covered = np.mean([int(yi in s) for s, yi in zip(sets, y)]) if n else 0.0
    per_class = {}
    for c in (0, 1):
        idx = [i for i, yi in enumerate(y) if yi == c]
        per_class[LABELS[c]] = (float(np.mean([int(y[i] in sets[i]) for i in idx]))
                                if idx else None)
    sizes = [len(s) for s in sets]
    return {
        "coverage": float(covered),
        "coverage_per_class": per_class,
        "mean_set_size": float(np.mean(sizes)) if n else 0.0,
        "frac_singleton_real": float(np.mean([s == {0} for s in sets])) if n else 0.0,
        "frac_singleton_fake": float(np.mean([s == {1} for s in sets])) if n else 0.0,
        "frac_both_review": float(np.mean([s == {0, 1} for s in sets])) if n else 0.0,
        "frac_empty": float(np.mean([len(s) == 0 for s in sets])) if n else 0.0,
    }


def expected_calibration_error(probs_fake, y, n_bins=10):
    """ECE for the positive (FAKE) probability."""
    probs_fake = np.asarray(probs_fake, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs_fake > edges[i]) & (probs_fake <= edges[i + 1]) if i else \
            (probs_fake >= edges[i]) & (probs_fake <= edges[i + 1])
        if m.sum():
            ece += m.mean() * abs(probs_fake[m].mean() - y[m].mean())
    return float(ece)
