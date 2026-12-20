"""Device vs. host test for multi-dimensional `gaussian_kde_nd`."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal

from numax.core.tensor import Static
from numax.stats import Generator, gaussian_kde_nd


def test_gaussian_kde_nd_gpu_matches_host() raises:
    var ctx = DeviceContext()
    var rng = Generator(19)
    var h_pts = rng.normal[DType.float32, 64, 2]()
    var g_pts = h_pts.to(ctx)
    var h_kde = gaussian_kde_nd[DType.float32].scott(h_pts)
    var g_kde = gaussian_kde_nd[DType.float32].scott(g_pts)

    var q_vals: List[Float32] = [0.0, 0.0, 1.0, -0.5, -1.2, 0.8]
    var h_q = Static[DType.float32, 3, 2](q_vals.copy())
    var g_q = Static[DType.float32, 3, 2](q_vals^, ctx)

    var h_res = h_kde.evaluate(h_q).to_host()
    var g_res = g_kde.evaluate[gpu=True](g_q).to_host()
    for i in range(3):
        assert_almost_equal(g_res[i], h_res[i], atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
