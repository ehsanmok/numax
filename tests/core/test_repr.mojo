"""Tests for Mojo 1.3 `reflect[T]`-derived `Writable` formatting across
numax's SciPy-style result and decomposition structs.
"""

from std.testing import TestSuite, assert_false, assert_true

from numax import FloatLike, Static, asarray
from numax.core._repr import write_struct
from numax.core.sorting import unique_counts
from numax.integrate import quad
from numax.linalg import eigh, lu, lu_factor, qr_factor, svd
from numax.optimize import minimize_scalar, root_scalar
from numax.stats import histogram, linregress, ttest_1samp


@fieldwise_init
struct _SampleWithPrivate(Movable, Writable):
    var value: Float64
    var _secret: Int
    var ok: Bool

    def write_to(self, mut writer: Some[Writer]):
        write_struct(self, writer)


def test_write_struct_skips_private_fields() raises:
    var s = _SampleWithPrivate(3.5, 42, True)
    var text = String(s)
    assert_true("_SampleWithPrivate(" in text)
    assert_true("value=3.5" in text)
    assert_true("ok=True" in text)
    assert_false("_secret" in text)
    assert_false("42" in text)


def _sq[T: FloatLike](x: T) -> T:
    return x * x


def _cube_minus_2[T: FloatLike](x: T) -> T:
    return x * x * x - T.constant(2.0)


def test_integrate_and_optimize_results_writable() raises:
    var q = quad[_sq](0.0, 1.0)
    var q_str = String(q)
    assert_true(q_str.startswith("QuadResult("))
    assert_true("value=" in q_str)
    assert_true("error=" in q_str)

    var r = root_scalar[_cube_minus_2](bracket=(1.0, 2.0))
    var r_str = String(r)
    assert_true(r_str.startswith("OptimizeResult("))
    assert_true("converged=True" in r_str)

    var m = minimize_scalar[_sq]((-2.0, 2.0))
    var m_str = String(m)
    assert_true(m_str.startswith("OptimizeResult("))
    assert_true("converged=True" in m_str)


def test_stats_and_core_results_writable() raises:
    var x = Static[DType.float64, 5]([1.0, 2.0, 3.0, 4.0, 5.0])
    var y = Static[DType.float64, 5]([2.0, 4.0, 6.0, 8.0, 10.0])

    var t = ttest_1samp(x, 0.0)
    var t_str = String(t)
    assert_true(t_str.startswith("TestResult("))
    assert_true("statistic=" in t_str)
    assert_true("pvalue=" in t_str)

    var lr = linregress(x, y)
    var lr_str = String(lr)
    assert_true(lr_str.startswith("LinregressResult("))
    assert_true("slope=" in lr_str)

    var h = histogram[bins=2](x)
    var h_str = String(h)
    assert_true(h_str.startswith("Histogram("))
    assert_true("counts=" in h_str)

    var u = unique_counts(asarray(List[Float64]([1.0, 2.0, 1.0, 3.0])))
    var u_str = String(u)
    assert_true(u_str.startswith("UniqueCountsResult("))
    assert_true("values=" in u_str)
    assert_true("counts=" in u_str)


def test_linalg_decompositions_writable() raises:
    var a = Static[DType.float64, 2, 2]([4.0, 1.0, 1.0, 3.0])
    var plu_res = lu(a)
    assert_true(String(plu_res).startswith("PLU("))

    var lu_res = lu_factor(a)
    assert_true(String(lu_res).startswith("LU("))

    var qr_res = qr_factor(a)
    assert_true(String(qr_res).startswith("QR("))

    var svd_res = svd(a)
    assert_true(String(svd_res).startswith("SVD("))

    var eig_res = eigh(a)
    assert_true(String(eig_res).startswith("Eigh("))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
