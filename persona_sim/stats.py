"""Multiple-comparison correction used by scripts/v2_analyze.py."""

from __future__ import annotations


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down. Returns adjusted p-values aligned with input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        a = min(1.0, (m - rank) * pvals[i])
        running = max(running, a)
        adj[i] = running
    return adj
