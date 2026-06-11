"""Evaluation metrics for data governance (paper Section 4.1), pure stdlib.

Given a list of :class:`Decision` and the matching gold-labelled
:class:`Sample` objects, :func:`curation_metrics` reports exactly the metrics
used in the paper's Table 3:

* **data_retention_rate** — fraction of samples the method keeps.
* **low_quality_filtering_rate** — recall of the *filter* action over samples
  whose gold label is ``FILTER`` (how much junk we actually remove).
* **high_value_retention_rate** — recall of the *retain* action over samples
  flagged ``gold_high_value`` (how much valuable knowledge we keep).
* **human_agreement** — 3-way label accuracy against the gold/human label.
* **macro_f1** — macro-averaged F1 over the three governance classes; the
  headline number for the (imbalanced) three-way decision.
* **f1** — binary F1 of the *low-quality detection* task (positive = should be
  filtered), reported alongside the filtering rate.

We also report Cohen's kappa for chance-corrected agreement.
"""

from __future__ import annotations

from typing import Dict, Sequence

from .schema import Decision, FILTER, RETAIN, REVIEW, Sample


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def binary_prf(y_true: Sequence[int], y_pred: Sequence[int], positive: int) -> Dict[str, float]:
    """Precision / recall / F1 for a one-vs-rest positive class."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if p == positive and t == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if p == positive and t != positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if p != positive and t == positive)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    return _safe_div(sum(1 for t, p in zip(y_true, y_pred) if t == p), len(y_true))


def cohen_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Cohen's kappa for chance-corrected agreement."""
    n = len(y_true)
    if n == 0:
        return 0.0
    labels = sorted(set(y_true) | set(y_pred))
    po = accuracy(y_true, y_pred)
    pe = 0.0
    for lab in labels:
        p_true = _safe_div(sum(1 for t in y_true if t == lab), n)
        p_pred = _safe_div(sum(1 for p in y_pred if p == lab), n)
        pe += p_true * p_pred
    return _safe_div(po - pe, 1.0 - pe) if pe < 1.0 else 1.0


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Macro-F1 over the *fixed* three governance classes.

    Averaging over the fixed (FILTER, REVIEW, RETAIN) set — rather than the
    classes that happen to appear — keeps the denominator constant, so scores
    stay comparable across methods and splits even if a class is absent.
    """
    if not y_true:
        return 0.0
    labels = (FILTER, REVIEW, RETAIN)
    return sum(binary_prf(y_true, y_pred, lab)["f1"] for lab in labels) / len(labels)


def krippendorff_alpha_ordinal(ratings: Sequence[Sequence[float]],
                               levels: int = 6) -> float:
    """Krippendorff's alpha with an ordinal (squared-distance) metric.

    ``ratings`` is a list of *units*, each a list of the ratings that unit
    received (e.g. one 0–5 score per judge/round). The field-standard
    reliability statistic for ordinal multi-rater data — Cohen's kappa treats
    categories as nominal and only handles two raters. Returns 1.0 for perfect
    agreement, ~0.0 for chance-level, and can be negative below chance.
    """
    units = [list(u) for u in ratings if len(u) >= 2]
    if not units:
        return 1.0

    def dist(a: float, b: float) -> float:
        return (a - b) ** 2

    # Observed disagreement: mean pairwise distance within units.
    d_obs_num = d_obs_den = 0.0
    pooled: list = []
    for u in units:
        m = len(u)
        for i in range(m):
            for j in range(i + 1, m):
                d_obs_num += dist(u[i], u[j])
                d_obs_den += 1
        pooled.extend(u)
    d_obs = d_obs_num / d_obs_den if d_obs_den else 0.0

    # Expected disagreement: mean pairwise distance across all ratings pooled.
    n = len(pooled)
    d_exp_num = d_exp_den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d_exp_num += dist(pooled[i], pooled[j])
            d_exp_den += 1
    d_exp = d_exp_num / d_exp_den if d_exp_den else 0.0

    if d_exp == 0.0:
        return 1.0
    return 1.0 - d_obs / d_exp


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    """3x3 confusion counts keyed as ``"gold->pred"``."""
    out: Dict[str, int] = {}
    for t in (FILTER, REVIEW, RETAIN):
        for p in (FILTER, REVIEW, RETAIN):
            out[f"{t}->{p}"] = sum(1 for a, b in zip(y_true, y_pred) if a == t and b == p)
    return out


def curation_metrics(decisions: Sequence[Decision], samples: Sequence[Sample]) -> Dict[str, float]:
    """Compute the paper's full metric suite for one method on one split."""
    if len(decisions) != len(samples):
        raise ValueError("decisions and samples must be aligned 1:1")

    y_pred = [d.label for d in decisions]
    y_true = [s.gold_label for s in samples]
    if any(t is None for t in y_true):
        raise ValueError("samples must carry gold_label for evaluation")

    n = len(samples)
    n_retained = sum(1 for p in y_pred if p == RETAIN)

    # Low-quality filtering: positive class = FILTER.
    filt = binary_prf(y_true, y_pred, FILTER)

    # High-value retention recall.
    hv_total = sum(1 for s in samples if s.gold_high_value)
    hv_kept = sum(1 for s, p in zip(samples, y_pred) if s.gold_high_value and p == RETAIN)

    # Selective-prediction view: REVIEW is an abstention. Coverage is the
    # fraction of samples the method decided on its own; selective accuracy is
    # the agreement on those decided samples (Trust-or-Escalate framing).
    decided = [(t, p) for t, p in zip(y_true, y_pred) if p != REVIEW]
    coverage = _safe_div(len(decided), n)
    selective_acc = _safe_div(sum(1 for t, p in decided if t == p), len(decided))

    return {
        "n": float(n),
        "data_retention_rate": _safe_div(n_retained, n),
        "low_quality_filtering_rate": filt["recall"],
        "filter_precision": filt["precision"],
        "high_value_retention_rate": _safe_div(hv_kept, hv_total),
        "human_agreement": accuracy(y_true, y_pred),
        "cohen_kappa": cohen_kappa(y_true, y_pred),
        "f1": filt["f1"],
        "macro_f1": macro_f1(y_true, y_pred),
        "coverage": coverage,
        "selective_accuracy": selective_acc,
    }


def format_metrics_table(rows: Dict[str, Dict[str, float]]) -> str:
    """Render a ``{method: metrics}`` mapping as a GitHub-flavoured md table."""
    cols = [
        ("data_retention_rate", "Retain %"),
        ("low_quality_filtering_rate", "Filter %"),
        ("high_value_retention_rate", "HighVal %"),
        ("human_agreement", "Agreement"),
        ("f1", "F1"),
    ]
    header = "| Method | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    for method, m in rows.items():
        cells = []
        for key, _ in cols:
            v = m[key]
            cells.append(f"{v * 100:.1f}" if key.endswith("rate") else f"{v:.3f}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
