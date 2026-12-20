"""GPU test for `differential_evolution_batched` running population evaluations
on the accelerator."""

from std.collections import Array
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.optimize import differential_evolution_batched

comptime f32 = DType.float32


def _sphere_shifted[dtype: DType](x: Array[Scalar[dtype], 3]) -> Scalar[dtype]:
    var d0 = x[0] - Scalar[dtype](1.5)
    var d1 = x[1] + Scalar[dtype](0.5)
    var d2 = x[2] - Scalar[dtype](2.0)
    return d0 * d0 + d1 * d1 + d2 * d2


def test_differential_evolution_batched_gpu() raises:
    var lo: Array[Scalar[f32], 3] = [-4.0, -4.0, -4.0]
    var hi: Array[Scalar[f32], 3] = [4.0, 4.0, 4.0]
    var res = differential_evolution_batched[3, _sphere_shifted, f32, True](
        lo, hi, popsize=64, maxiter=250, seed=7
    )
    assert_true(res.f_x < 1e-5)
    var xh = res.x.to_host()
    assert_almost_equal(Float64(xh[0]), 1.5, atol=1e-2)
    assert_almost_equal(Float64(xh[1]), -0.5, atol=1e-2)
    assert_almost_equal(Float64(xh[2]), 2.0, atol=1e-2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
