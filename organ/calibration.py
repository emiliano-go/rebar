"""Calibration and selective-prediction metrics shared by RSC-1/reporting."""
from __future__ import annotations

import math

Z95 = 1.959963984540054


def wilson_interval(k, n, z=Z95):
    """Wilson score interval for a binomial proportion; (0, 0) for n=0."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (max(0.0, centre - half), min(1.0, centre + half))


def _bins_equal_mass(pairs, n_bins):
    ordered = sorted(pairs, key=lambda x: x[0])
    n = len(ordered)
    if n == 0:
        return []
    out = []
    for i in range(min(n_bins, n)):
        lo = i * n // min(n_bins, n)
        hi = (i + 1) * n // min(n_bins, n)
        if hi <= lo:
            continue
        chunk = ordered[lo:hi]
        out.append(chunk)
    return out


def calibration_metrics(pairs, n_bins=15):
    """ECE/MCE/Brier/NLL/reliability for ``[(confidence, correct_bool)]``.

    Uses equal-mass bins for ECE/MCE and always returns numbers, never raises
    on an empty list. Confidence is clipped away from 0/1 for log loss.
    """
    clean = []
    for conf, correct in pairs or []:
        c = float(conf)
        if not math.isfinite(c):
            continue
        clean.append((min(1.0, max(0.0, c)), 1 if correct else 0))
    n = len(clean)
    if n == 0:
        return {"n": 0, "accuracy": None, "mean_confidence": None,
                "ece": None, "mce": None, "brier": None, "nll": None,
                "bins": []}
    acc = sum(y for _, y in clean) / n
    mean_conf = sum(c for c, _ in clean) / n
    bins = []
    ece = 0.0
    mce = 0.0
    for chunk in _bins_equal_mass(clean, max(1, int(n_bins))):
        m = len(chunk)
        if not m:
            continue
        mc = sum(c for c, _ in chunk) / m
        ma = sum(y for _, y in chunk) / m
        gap = abs(mc - ma)
        ece += (m / n) * gap
        mce = max(mce, gap)
        bins.append({"n": m, "mean_confidence": round(mc, 6),
                     "accuracy": round(ma, 6), "gap": round(gap, 6)})
    brier = sum((c - y) ** 2 for c, y in clean) / n
    eps = 1e-12
    nll = -sum(
        y * math.log(max(c, eps)) + (1 - y) * math.log(max(1.0 - c, eps))
        for c, y in clean) / n
    return {"n": n, "accuracy": round(acc, 6),
            "mean_confidence": round(mean_conf, 6),
            "ece": round(ece, 6), "mce": round(mce, 6),
            "brier": round(brier, 6), "nll": round(nll, 6),
            "bins": bins}


def risk_coverage(pairs, coverages=(0.8, 0.6)):
    """Error at requested coverage fractions over scored predictions.

    ``pairs`` are ``(confidence, correct_bool)`` for predictions the router
    actually made. Higher confidence is kept first; a requested coverage
    above 1.0 is capped at the available predictions.
    """
    clean = []
    for conf, correct in pairs or []:
        c = float(conf)
        if not math.isfinite(c):
            continue
        clean.append((min(1.0, max(0.0, c)), 1 if correct else 0))
    clean.sort(key=lambda x: -x[0])
    n = len(clean)
    out = []
    for want in coverages:
        if n == 0:
            out.append({"requested": float(want), "coverage": 0.0,
                        "n": 0, "errors": 0, "error_rate": None,
                        "threshold": None})
            continue
        k = max(1, min(n, int(math.ceil(float(want) * n))))
        kept = clean[:k]
        errors = sum(1 - y for _, y in kept)
        out.append({"requested": float(want), "coverage": round(k / n, 6),
                    "n": k, "errors": errors,
                    "error_rate": round(errors / k, 6),
                    "threshold": round(kept[-1][0], 6)})
    return out


def risk_coverage_curve(pairs, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """Coverage/error as the acceptance threshold rises."""
    clean = []
    for conf, correct in pairs or []:
        c = float(conf)
        if not math.isfinite(c):
            continue
        clean.append((min(1.0, max(0.0, c)), 1 if correct else 0))
    n = len(clean)
    out = []
    for t in thresholds:
        kept = [(c, y) for c, y in clean if c >= float(t)]
        errors = sum(1 - y for _, y in kept)
        out.append({"threshold": float(t),
                    "coverage": round(len(kept) / n, 6) if n else 0.0,
                    "n": len(kept), "errors": errors,
                    "error_rate": round(errors / len(kept), 6)
                    if kept else None})
    return out
