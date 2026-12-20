"""Small statistics helpers, standard library only.

Everything here is exact or a seeded resample, so a table printed twice is the same table.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import random

Z95 = 1.959963984540054


def mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("mean of an empty sequence")
    return math.fsum(xs) / len(xs)


def sd(xs: Sequence[float]) -> float | None:
    """Sample standard deviation (n - 1); ``None`` for fewer than two values."""
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def median(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("median of an empty sequence")
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def pooled_sd(groups: Sequence[Sequence[float]]) -> float | None:
    """Within-group standard deviation pooled over groups with at least two values."""
    num = 0.0
    dof = 0
    for g in groups:
        if len(g) >= 2:
            m = mean(g)
            num += math.fsum((x - m) ** 2 for x in g)
            dof += len(g) - 1
    return math.sqrt(num / dof) if dof else None


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # the bounds are exactly 0 and 1 at k = 0 and k = n
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def binom_cdf_half(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 1/2), exact."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test from the two discordant counts of a paired comparison."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf_half(min(only_a, only_b), n))


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test for the table [[a, b], [c, d]]: the sum of the probabilities of every table with the
    same margins that is no more likely than the observed one."""
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2
    if total == 0:
        return 1.0

    def prob(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(total, col1)

    observed = prob(a)
    lo, hi = max(0, col1 - row2), min(row1, col1)
    return min(1.0, math.fsum(p for p in (prob(x) for x in range(lo, hi + 1)) if p <= observed * (1 + 1e-9)))


def paired_bootstrap_ci(
    diffs: Sequence[float], *, reps: int = 2000, seed: int = 2026, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of the mean of ``diffs`` when the items are resampled with replacement."""
    if not diffs:
        raise ValueError("no differences to resample")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(math.fsum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    lo = means[int(((1 - level) / 2) * reps)]
    hi = means[min(reps - 1, int((1 - (1 - level) / 2) * reps))]
    return lo, hi


def ranks(xs: Sequence[float]) -> list[float]:
    """Average ranks (1-based, ties share their mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks)."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need two sequences of equal length, at least 2")
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(math.fsum((a - mx) ** 2 for a in rx) * math.fsum((b - my) ** 2 for b in ry))
    if den == 0:
        raise ValueError("a sequence is constant")
    return num / den
