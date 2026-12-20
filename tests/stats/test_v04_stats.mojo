"""Tests for v0.4 stats additions: `shapiro`, `anderson`, `dirichlet`,
`wishart`, and multi-dimensional `gaussian_kde_nd`."""

from std.math import exp, pi
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Static
from numax.stats import (
    Generator,
    anderson,
    dirichlet,
    gaussian_kde_nd,
    shapiro,
    wishart,
)


def test_shapiro_and_anderson_match_scipy() raises:
    var x = Static[DType.float64, 10](
        [0.1, 0.5, 0.9, 1.2, 1.5, 1.8, 2.3, 2.8, 3.1, 3.9]
    )
    # SciPy: ShapiroResult(statistic=0.9770752649, pvalue=0.9476172239)
    var sw = shapiro(x)
    assert_almost_equal(sw.statistic, 0.9770752649, atol=1e-5)
    assert_almost_equal(sw.pvalue, 0.9476172239, atol=2e-3)

    # Strongly non-normal sample yields small p-value.
    var skewed = Static[DType.float64, 16](
        [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
            0.06,
            0.07,
            0.08,
            0.09,
            0.10,
            0.12,
            0.15,
            0.20,
            1.5,
            5.0,
            20.0,
        ]
    )
    var sw_sk = shapiro(skewed)
    assert_true(sw_sk.pvalue < 1e-4)

    # SciPy anderson reference for x:
    # norm:     0.137182, crit=[0.511, 0.575, 0.685, 0.795, 0.943]
    # expon:    0.459523, crit=[0.864, 1.002, 1.246, 1.501, 1.848]
    # logistic: 0.161937, crit=[0.416, 0.549, 0.644, 0.750, 0.884, 0.985]
    # gumbel:   0.272396, crit=[0.446, 0.599, 0.712, 0.825, 0.976]
    var ad_n = anderson(x, "norm")
    assert_almost_equal(ad_n.statistic, 0.137182, atol=1e-4)
    assert_almost_equal(ad_n.critical_values[2], 0.685, atol=2e-3)

    var ad_e = anderson(x, "expon")
    assert_almost_equal(ad_e.statistic, 0.459523, atol=1e-4)
    assert_almost_equal(ad_e.critical_values[2], 1.246, atol=2e-3)

    var ad_l = anderson(x, "logistic")
    assert_almost_equal(ad_l.statistic, 0.161937, atol=1e-4)
    assert_almost_equal(ad_l.critical_values[2], 0.644, atol=2e-3)

    var ad_g = anderson(x, "gumbel")
    assert_almost_equal(ad_g.statistic, 0.272396, atol=1e-4)
    assert_almost_equal(ad_g.critical_values[2], 0.712, atol=2e-3)


def test_dirichlet_and_wishart_match_scipy() raises:
    var p = Static[DType.float64, 3]([0.2, 0.3, 0.5])
    var alpha = Static[DType.float64, 3]([2.0, 3.0, 4.0])
    # SciPy: logpdf = 2.0228711902, entropy = -1.3125533958
    assert_almost_equal(dirichlet.logpdf(p, alpha), 2.0228711902, atol=1e-7)
    assert_almost_equal(dirichlet.pdf(p, alpha), exp(2.0228711902), atol=1e-6)
    assert_almost_equal(dirichlet.entropy(alpha), -1.3125533958, atol=1e-6)
    var dm = dirichlet.mean(alpha).to_host()
    assert_almost_equal(dm[0], 2.0 / 9.0, atol=1e-12)
    assert_almost_equal(dm[2], 4.0 / 9.0, atol=1e-12)

    var rng = Generator(42)
    var draws = dirichlet.rvs(alpha, 500, rng)
    var dh = draws.to_host()
    var sum0 = 0.0
    for i in range(500):
        var row_s = dh[i * 3] + dh[i * 3 + 1] + dh[i * 3 + 2]
        assert_almost_equal(row_s, 1.0, atol=1e-12)
        sum0 += dh[i * 3]
    assert_almost_equal(sum0 / 500.0, 2.0 / 9.0, atol=0.03)

    # SciPy wishart: W=[[2.5, 0.6], [0.6, 1.8]], df=5, scale=[[1.2, 0.2], [0.2, 0.9]]
    # logpdf = -5.0049474036, entropy = 6.8693794491
    var W = Static[DType.float64, 2, 2]([2.5, 0.6, 0.6, 1.8])
    var S = Static[DType.float64, 2, 2]([1.2, 0.2, 0.2, 0.9])
    assert_almost_equal(wishart.logpdf(W, 5.0, S), -5.0049474036, atol=1e-7)
    assert_almost_equal(wishart.entropy(5.0, S), 6.8693794491, atol=1e-6)

    # Empirical mean of Wishart draws == df * scale.
    var w00 = 0.0
    var w01 = 0.0
    var w11 = 0.0
    for _ in range(400):
        var sample = wishart.rvs(5.0, S, rng).to_host()
        assert_almost_equal(sample[1], sample[2], atol=1e-12)  # symmetric
        assert_true(
            sample[0] > 0.0
            and sample[0] * sample[3] - sample[1] * sample[1] > 0.0
        )
        w00 += sample[0]
        w01 += sample[1]
        w11 += sample[3]
    assert_almost_equal(w00 / 400.0, 6.0, atol=0.7)
    assert_almost_equal(w01 / 400.0, 1.0, atol=0.5)
    assert_almost_equal(w11 / 400.0, 4.5, atol=0.6)


def test_multidimensional_gaussian_kde() raises:
    var rng = Generator(7)
    var pts = rng.normal[DType.float64, 200, 2]()
    var kde = gaussian_kde_nd[DType.float64].scott(pts)
    var q = Static[DType.float64, 3, 2]([0.0, 0.0, 1.0, 0.0, 3.0, 3.0])
    var density = kde.evaluate(q).to_host()
    # Standard 2-D normal peak at origin is 1/(2*pi) ~= 0.159, decaying outward.
    assert_true(density[0] > density[1])
    assert_true(density[1] > density[2])
    assert_almost_equal(density[0], 1.0 / (2.0 * pi), atol=0.05)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
