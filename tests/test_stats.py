from fractions import Fraction
from itertools import product
import math

import pytest

from local_model_eval_history import stats


def test_mean_sd_median():
    assert stats.mean([1, 2, 3, 4]) == 2.5
    assert stats.sd([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.138089935, rel=1e-9)
    assert stats.sd([5.0]) is None
    assert stats.median([3, 1, 2]) == 2
    assert stats.median([4, 1, 3, 2]) == 2.5
    for fn in (stats.mean, stats.median):
        with pytest.raises(ValueError):
            fn([])


def test_pooled_sd_ignores_single_run_groups():
    # two groups with sd 1 and 2 (n=3 and n=3): pooled = sqrt((2*1 + 2*4) / 4)
    assert stats.pooled_sd([[1, 2, 3], [2, 4, 6], [9.0]]) == pytest.approx(math.sqrt(10 / 4))
    assert stats.pooled_sd([[1.0], [2.0]]) is None


def test_wilson_zero_successes_has_a_closed_form():
    # k = 0: lower bound 0, upper bound z^2 / (n + z^2)
    lo, hi = stats.wilson(0, 60)
    assert lo == 0.0
    assert hi == pytest.approx(stats.Z95**2 / (60 + stats.Z95**2))


def test_wilson_known_values():
    lo, hi = stats.wilson(5, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.2366, 0.7634)
    lo, hi = stats.wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-4)


@pytest.mark.parametrize("k,n", [(-1, 5), (6, 5), (0, 0)])
def test_wilson_rejects_bad_counts(k, n):
    with pytest.raises(ValueError):
        stats.wilson(k, n)


def test_mcnemar_exact_known_values():
    assert stats.mcnemar_exact(0, 4) == pytest.approx(0.125)
    assert stats.mcnemar_exact(4, 0) == pytest.approx(0.125)
    assert stats.mcnemar_exact(3, 3) == 1.0
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(1, 3) == pytest.approx(0.625)


def _fisher_by_enumeration(a: int, b: int, c: int, d: int) -> Fraction:
    """Independent check: list every 2x2 table with the same margins with exact fractions."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2

    def p(x: int) -> Fraction:
        return Fraction(math.comb(r1, x) * math.comb(r2, c1 - x), math.comb(n, c1))

    obs = p(a)
    return sum((p(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if p(x) <= obs), Fraction(0))


def test_fisher_matches_enumeration_on_every_small_table():
    for a, b, c, d in product(range(7), repeat=4):
        if a + b + c + d == 0:
            continue
        assert stats.fisher_exact(a, b, c, d) == pytest.approx(float(_fisher_by_enumeration(a, b, c, d)), abs=1e-12)


def test_fisher_classic_example():
    # the tea-tasting table: 3 1 / 1 3 -> two-sided p = 34/70
    assert stats.fisher_exact(3, 1, 1, 3) == pytest.approx(34 / 70)


def test_bootstrap_is_seeded_and_brackets_a_constant():
    xs = [0.5, -1.0, 2.0, 0.0, 1.5, -0.5]
    assert stats.paired_bootstrap_ci(xs) == stats.paired_bootstrap_ci(xs)
    many = [math.sin(i) * 3 for i in range(60)]  # enough distinct values that two seeds give different percentiles
    assert stats.paired_bootstrap_ci(many, seed=1) != stats.paired_bootstrap_ci(many, seed=2)
    assert stats.paired_bootstrap_ci([3.0] * 20) == (3.0, 3.0)
    lo, hi = stats.paired_bootstrap_ci(xs)
    assert lo <= stats.mean(xs) <= hi
    with pytest.raises(ValueError):
        stats.paired_bootstrap_ci([])


def test_spearman():
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert stats.ranks([5, 5, 1]) == [2.5, 2.5, 1.0]
    with pytest.raises(ValueError):
        stats.spearman([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        stats.spearman([1], [1])
