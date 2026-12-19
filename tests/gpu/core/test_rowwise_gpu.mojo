"""Two-pass multi-CTA `reduce_all[gpu=True]` against host at both an
exact chunk multiple (`65536`) and a ragged tail length (`70003`)."""

from std.math import sin
from std.testing import TestSuite, assert_almost_equal

from max.gpu.host import DeviceContext

from numax.core.tensor import Static
from numax.linalg import dot, nrm2
from numax.stats import max as tmax, min as tmin, sum as tsum

comptime f32 = DType.float32


def _make[n: Int](salt: Float32) -> List[Scalar[f32]]:
    var out = List[Scalar[f32]](capacity=n)
    for i in range(n):
        out.append(sin(Float32(i) * 0.013 + salt))
    return out^


def test_two_pass_gpu_reductions_exact_and_ragged_match_host() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()

    # Exact multiple of 512 * simd_width (65536)
    var a1 = _make[65536](0.1)
    var b1 = _make[65536](0.7)
    var ga1 = Static[f32, 65536](a1.copy(), gpu)
    var gb1 = Static[f32, 65536](b1.copy(), gpu)
    var ca1 = Static[f32, 65536](a1^, cpu)
    var cb1 = Static[f32, 65536](b1^, cpu)

    assert_almost_equal(
        Float64(tsum[gpu=True](ga1)), Float64(tsum(ca1)), rtol=1e-4, atol=1e-3
    )
    assert_almost_equal(
        Float64(tmin[gpu=True](ga1)), Float64(tmin(ca1)), atol=1e-6
    )
    assert_almost_equal(
        Float64(tmax[gpu=True](ga1)), Float64(tmax(ca1)), atol=1e-6
    )
    assert_almost_equal(
        Float64(dot[gpu=True](ga1, gb1)),
        Float64(dot(ca1, cb1)),
        rtol=1e-4,
        atol=1e-3,
    )
    assert_almost_equal(
        Float64(nrm2[gpu=True](ga1)), Float64(nrm2(ca1)), rtol=1e-4, atol=1e-3
    )

    # Ragged length exercising the tail pass (70003)
    var a2 = _make[70003](0.3)
    var b2 = _make[70003](1.1)
    var ga2 = Static[f32, 70003](a2.copy(), gpu)
    var gb2 = Static[f32, 70003](b2.copy(), gpu)
    var ca2 = Static[f32, 70003](a2^, cpu)
    var cb2 = Static[f32, 70003](b2^, cpu)

    assert_almost_equal(
        Float64(tsum[gpu=True](ga2)), Float64(tsum(ca2)), rtol=1e-4, atol=1e-3
    )
    assert_almost_equal(
        Float64(tmin[gpu=True](ga2)), Float64(tmin(ca2)), atol=1e-6
    )
    assert_almost_equal(
        Float64(tmax[gpu=True](ga2)), Float64(tmax(ca2)), atol=1e-6
    )
    assert_almost_equal(
        Float64(dot[gpu=True](ga2, gb2)),
        Float64(dot(ca2, cb2)),
        rtol=1e-4,
        atol=1e-3,
    )
    assert_almost_equal(
        Float64(nrm2[gpu=True](ga2)), Float64(nrm2(ca2)), rtol=1e-4, atol=1e-3
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
