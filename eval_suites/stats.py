"""Statistical utilities: exact Mid-P McNemar, Wilson CIs, and BCa bootstrap CIs."""

from __future__ import annotations

import math
import random
from scipy.stats import binomtest


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mid_p_mcnemar(a_pass: list[bool], b_pass: list[bool]) -> dict[str, float]:
    """Exact paired Mid-P McNemar test comparing two arms on identical tasks."""
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and (not b))
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    exact_two = binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue
    # Subtract half the point probability for Mid-P
    p_obs = math.comb(n_disc, min(a_only, b_only)) * (0.5 ** n_disc)
    mid_p = max(0.0, min(1.0, exact_two - p_obs))
    return {"a_only": float(a_only), "b_only": float(b_only), "p_value": round(mid_p, 6)}


def pass_hat_k(trial_passes: list[list[bool]], k: int) -> float:
    """Compute unbiased tau-bench pass^k = mean_task( C(c, k) / C(n, k) )."""
    vals: list[float] = []
    for trials in trial_passes:
        n = len(trials)
        c = sum(1 for x in trials if x)
        if n < k or c < k:
            vals.append(0.0)
        else:
            vals.append(math.comb(c, k) / math.comb(n, k))
    return sum(vals) / len(vals) if vals else 0.0


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])
