"""Ranking metrics used by the paper: HIT@K, MRR@K, NDCG@K (single ground-truth item per dialogue)."""
from __future__ import annotations

import math
from collections.abc import Sequence

KS = (5, 10)


def rank_of(ranked: Sequence[int], target: int) -> int | None:
    """1-based rank of `target` in `ranked`, or None if absent."""
    try:
        return list(ranked).index(target) + 1
    except ValueError:
        return None


def metrics_for(ranked: Sequence[int], target: int, ks: Sequence[int] = KS) -> dict[str, float]:
    r = rank_of(ranked, target)
    out: dict[str, float] = {}
    for k in ks:
        ok = r is not None and r <= k
        out[f"HIT@{k}"] = 1.0 if ok else 0.0
        out[f"MRR@{k}"] = 1.0 / r if ok else 0.0
        out[f"NDCG@{k}"] = 1.0 / math.log2(r + 1) if ok else 0.0  # one relevant item => IDCG = 1
    return out


def aggregate(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def paired_bootstrap_p(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0) -> float:
    """One-sided p-value that mean(a) > mean(b) on paired per-dialogue scores (replaces the paper's t-test)."""
    import random

    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs:
        return 1.0
    m = len(diffs)
    worse = 0
    for _ in range(n):
        s = sum(diffs[rng.randrange(m)] for _ in range(m)) / m
        if s <= 0:
            worse += 1
    return worse / n
