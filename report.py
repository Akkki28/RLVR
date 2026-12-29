"""Formatting helpers for percentages and statistics."""
import numpy as np


def pct(new, old):
    """Percentage change relative to |old|, so it has the right sign for Pong too."""
    if abs(old) < 1e-9:
        return "n/a (baseline 0)"
    change = 100 * (new - old) / abs(old)
    word = "improved" if change > 0 else "degraded" if change < 0 else "no change"
    return f"{change:+.1f}% ({word})"


def stats(result):
    s, n = np.array(result["scores"], float), np.array(result["lengths"], float)
    return dict(n=len(s), mean=s.mean(), std=s.std(ddof=1) if len(s) > 1 else 0.0,
                median=float(np.median(s)), min=s.min(), max=s.max(), length=n.mean())