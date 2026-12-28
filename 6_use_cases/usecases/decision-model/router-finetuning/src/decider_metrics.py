"""
Decision-model metrics — accuracy, calibration (Brier / ECE), the reliability diagram,
and the business number: coverage at a target error budget.

Everything operates on a list of prediction dicts, so it is model-agnostic and unit-tested
on CPU:

    {"qid": "department",
     "gold": "financial_advisor",
     "pred": "financial_advisor",
     "confidence": 0.903,                 # max option probability
     "correct": true,
     "probs": {"billing": 0.03, ..., "financial_advisor": 0.903}}   # optional

`probs` enables a proper multiclass Brier; without it Brier falls back to the top-label
form (confidence vs correctness), which equals the multiclass value for noul.
"""
from __future__ import annotations

import logging
import math

LOG = logging.getLogger("decider-job.metrics")


def accuracy(preds: list[dict]) -> float:
    if not preds:
        return float("nan")
    return sum(1.0 for p in preds if p["correct"]) / len(preds)


def _norm_option(x) -> str:
    """Normalise a label / option key so gold and prob-dict keys compare across types
    (bool True vs 'true', int 1 vs '1', case differences)."""
    if isinstance(x, bool):
        return "true" if x else "false"
    return str(x).strip().lower()


def brier(preds: list[dict]) -> float:
    """Mean squared error of the predicted probabilities against the one-hot gold.
    Multiclass when `probs` is present, else top-label (conf vs correctness)."""
    if not preds:
        return float("nan")
    total = 0.0
    for p in preds:
        probs = p.get("probs")
        if probs:
            gold = _norm_option(p["gold"])
            for opt, pr in probs.items():
                y = 1.0 if _norm_option(opt) == gold else 0.0
                total += (pr - y) ** 2
        else:
            conf, y = p["confidence"], (1.0 if p["correct"] else 0.0)
            total += (conf - y) ** 2
    return total / len(preds)


def expected_calibration_error(preds: list[dict], n_bins: int = 10) -> float:
    """ECE over confidence bins: sum_b (|bin| / N) * |acc_b - conf_b|."""
    if not preds:
        return float("nan")
    bins = reliability_bins(preds, n_bins)
    n = len(preds)
    return sum(b["count"] / n * abs(b["accuracy"] - b["confidence"]) for b in bins if b["count"])


def reliability_bins(preds: list[dict], n_bins: int = 10) -> list[dict]:
    """Group predictions into equal-width confidence bins; return per-bin
    (confidence, accuracy, count) for the reliability diagram."""
    buckets: list[list] = [[] for _ in range(n_bins)]
    for p in preds:
        c = min(max(p["confidence"], 0.0), 1.0)
        idx = min(int(c * n_bins), n_bins - 1)
        buckets[idx].append(p)
    out = []
    for i, b in enumerate(buckets):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if b:
            conf = sum(x["confidence"] for x in b) / len(b)
            acc = sum(1.0 for x in b if x["correct"]) / len(b)
        else:
            conf, acc = (lo + hi) / 2, 0.0
        out.append({"lo": lo, "hi": hi, "confidence": conf, "accuracy": acc, "count": len(b)})
    return out


def confident_errors(preds: list[dict], threshold: float = 0.9) -> int:
    """Wrong predictions made at or above `threshold` confidence — the ones that hurt
    most in automation. A fine-tune must not increase this vs the baseline."""
    return sum(1 for p in preds if p["confidence"] >= threshold and not p["correct"])


def coverage_at_error(preds: list[dict], error_budget: float = 0.05) -> dict:
    """Highest fraction of decisions you can automate while keeping the error rate among
    automated ones <= error_budget, by thresholding on confidence. Returns the coverage,
    the confidence cutoff, and the realised error at that cutoff."""
    if not preds:
        return {"coverage": 0.0, "threshold": 1.0, "error": 0.0, "error_budget": error_budget}
    ranked = sorted(preds, key=lambda p: p["confidence"], reverse=True)
    n = len(ranked)
    best = {"coverage": 0.0, "threshold": 1.0, "error": 0.0, "error_budget": error_budget}
    wrong = 0
    for k, p in enumerate(ranked, start=1):
        if not p["correct"]:
            wrong += 1
        err = wrong / k
        if err <= error_budget:
            best = {"coverage": k / n, "threshold": p["confidence"], "error": err,
                    "error_budget": error_budget}
    return best


def summarize(label: str, preds: list[dict], error_budget: float = 0.05,
              conf_threshold: float = 0.9) -> dict:
    cov = coverage_at_error(preds, error_budget)
    return {
        "model": label,
        "n": len(preds),
        "accuracy": round(accuracy(preds), 4),
        "brier": round(brier(preds), 4),
        "ece": round(expected_calibration_error(preds), 4),
        "confident_errors": confident_errors(preds, conf_threshold),
        "coverage_at_error": round(cov["coverage"], 4),
        "coverage_threshold": round(cov["threshold"], 4),
        "coverage_error_budget": error_budget,
    }


# ---------------------------------------------------------------------------
# Plot: reliability diagram (base vs fine-tuned) + a metrics bar chart
# ---------------------------------------------------------------------------
def plot_reliability(path: str, named_preds: dict[str, list[dict]], n_bins: int = 10) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        LOG.warning("matplotlib unavailable (%s); skipping reliability plot.", e)
        return False

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    for label, preds in named_preds.items():
        bins = [b for b in reliability_bins(preds, n_bins) if b["count"]]
        xs = [b["confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability diagram (new route)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    LOG.info("saved reliability diagram -> %s", path)
    return True


def plot_metrics(path: str, summaries: list[dict]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:  # noqa: BLE001
        LOG.warning("matplotlib unavailable (%s); skipping metrics chart.", e)
        return False

    metrics = ["accuracy", "coverage_at_error"]          # higher is better
    inv = ["brier", "ece"]                                # lower is better
    cols = metrics + inv
    x = np.arange(len(cols))
    w = 0.8 / max(len(summaries), 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, s in enumerate(summaries):
        ax.bar(x + i * w, [s[c] for c in cols], w, label=s["model"])
    ax.set_xticks(x + w * (len(summaries) - 1) / 2)
    ax.set_xticklabels([c + ("\n(lower=better)" if c in inv else "") for c in cols])
    ax.set_ylabel("value")
    ax.set_title("Decision model: released (zero-shot) vs fine-tuned")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    LOG.info("saved metrics chart -> %s", path)
    return True


def _isnan(x) -> bool:
    try:
        return math.isnan(x)
    except TypeError:
        return False


# ---------------------------------------------------------------------------
# Per-class confusion + precision/recall/F1 (for the headline choice question).
# This shows WHERE a model fails — e.g. whether the base model's errors
# concentrate on the new `code` route.
# ---------------------------------------------------------------------------
def confusion_matrix(preds: list[dict], labels: list | None = None):
    """Return (labels, matrix) where matrix[i][j] = # gold class i predicted as j."""
    if labels is None:
        labels = sorted({str(p["gold"]) for p in preds} | {str(p["pred"]) for p in preds})
    idx = {str(l): i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for p in preds:
        gi, pj = idx.get(str(p["gold"])), idx.get(str(p["pred"]))
        if gi is not None and pj is not None:
            m[gi][pj] += 1
    return labels, m


def per_class_prf(preds: list[dict], labels: list | None = None) -> dict:
    """Precision / recall / F1 / support per class."""
    labels, m = confusion_matrix(preds, labels)
    out = {}
    for i, lab in enumerate(labels):
        tp = m[i][i]
        fn = sum(m[i]) - tp
        fp = sum(m[r][i] for r in range(len(labels))) - tp
        support = sum(m[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[str(lab)] = {"precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(f1, 4), "support": support}
    return out


# ---------------------------------------------------------------------------
# Post-hoc confidence calibration (fit on a calibration set, applied to dev).
# Temperature scaling (what the model ships) can only rescale globally; isotonic and
# Platt can correct a non-uniform miscalibration like the under-confidence seen on real
# traffic. These map the model's confidence -> P(correct); accuracy (the argmax) is
# unchanged, only the confidence (and thus ECE / coverage / confident-errors) moves.
# ---------------------------------------------------------------------------
def fit_isotonic(xs: list, ys: list):
    """Non-decreasing isotonic fit (pool-adjacent-violators) of y=P(correct) on x=confidence.
    Returns a calibrator function; pure python, no sklearn."""
    import bisect

    if not xs:
        return lambda x: x
    # Group identical x and average their y first (correct handling of ties), then PAV.
    gx, gy, gw = [], [], []
    for x, y in sorted(zip(xs, ys)):
        if gx and gx[-1] == x:
            n = gw[-1]
            gy[-1] = (gy[-1] * n + y) / (n + 1)
            gw[-1] = n + 1
        else:
            gx.append(x)
            gy.append(float(y))
            gw.append(1)

    blocks = []  # [mean, weight, n_groups]
    for m, w in zip(gy, gw):
        blocks.append([m, w, 1])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    fitted = []  # one value per group, aligned to gx
    for m, _w, ng in blocks:
        fitted.extend([m] * ng)

    def cal(x: float) -> float:
        i = bisect.bisect_right(gx, x) - 1
        i = min(max(i, 0), len(fitted) - 1)
        return min(1.0, max(0.0, fitted[i]))

    return cal


def fit_platt(xs: list, ys: list, iters: int = 800, lr: float = 0.5):
    """1-D logistic (Platt) fit: P(correct) = sigmoid(a*conf + b). Returns a calibrator."""
    a, b = 1.0, 0.0
    n = len(xs) or 1
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            z = a * x + b
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            ga += (p - y) * x
            gb += (p - y)
        a -= lr * ga / n
        b -= lr * gb / n

    def cal(x: float) -> float:
        z = a * x + b
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    return cal


def recalibrate_preds(preds: list[dict], cal) -> list[dict]:
    """Return a copy of preds with confidence replaced by cal(confidence). `probs` is
    dropped so Brier falls back to the (calibration-sensitive) top-label form."""
    out = []
    for p in preds:
        q = dict(p)
        q["confidence"] = min(1.0, max(0.0, cal(p["confidence"])))
        q["probs"] = None
        out.append(q)
    return out


def plot_confusion(path: str, labels: list, matrix: list, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:  # noqa: BLE001
        LOG.warning("matplotlib unavailable (%s); skipping confusion plot.", e)
        return False
    arr = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(1.4 * len(labels) + 2, 1.4 * len(labels) + 2))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    thresh = arr.max() / 2 if arr.max() else 0.5
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > thresh else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    LOG.info("saved confusion matrix -> %s", path)
    return True
