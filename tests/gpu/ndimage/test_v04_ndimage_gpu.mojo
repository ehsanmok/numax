"""Device vs. host tests for v0.4 ndimage routines (`affine_transform`, `rotate`,
`binary_opening`, `binary_closing`, `grey_erosion`, `grey_dilation`, per-axis
`gaussian_filter`)."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal

from numax.core.tensor import Static
from numax.ndimage import (
    affine_transform,
    binary_closing,
    binary_opening,
    gaussian_filter,
    grey_dilation,
    grey_erosion,
    rotate,
)


def test_v04_ndimage_gpu_matches_host() raises:
    var ctx = DeviceContext()
    var vals = List[Float32](capacity=16)
    for i in range(16):
        vals.append(Float32(i + 1))
    var h_img = Static[DType.float32, 4, 4](vals.copy())
    var g_img = Static[DType.float32, 4, 4](vals^, ctx)

    var h_mat = Static[DType.float32, 2, 2]([0.0, 1.0, 1.0, 0.0])
    var g_mat = Static[DType.float32, 2, 2]([0.0, 1.0, 1.0, 0.0], ctx)

    var h_aff = affine_transform(h_img, h_mat, order=1).to_host()
    var g_aff = affine_transform[gpu=True](g_img, g_mat, order=1).to_host()
    for i in range(16):
        assert_almost_equal(g_aff[i], h_aff[i], atol=1e-5)

    var h_rot = rotate(h_img, 90.0, reshape=False, order=1).to_host()
    var g_rot = rotate[gpu=True](g_img, 90.0, reshape=False, order=1).to_host()
    for i in range(16):
        assert_almost_equal(g_rot[i], h_rot[i], atol=1e-5)

    var h_ge = grey_erosion(h_img, size=3).to_host()
    var g_ge = grey_erosion[gpu=True](g_img, size=3).to_host()
    var h_gd = grey_dilation(h_img, size=3).to_host()
    var g_gd = grey_dilation[gpu=True](g_img, size=3).to_host()
    for i in range(16):
        assert_almost_equal(g_ge[i], h_ge[i], atol=1e-5)
        assert_almost_equal(g_gd[i], h_gd[i], atol=1e-5)

    var sig: List[Float64] = [0.8, 1.2]
    var h_gf = gaussian_filter(h_img, sig).to_host()
    var g_gf = gaussian_filter[gpu=True](g_img, sig).to_host()
    for i in range(16):
        assert_almost_equal(g_gf[i], h_gf[i], atol=1e-4)

    var mask_vals: List[Float32] = [
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        0,
        0,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
    ]
    var h_m = Static[DType.float32, 4, 4](mask_vals.copy())
    var g_m = Static[DType.float32, 4, 4](mask_vals^, ctx)
    var h_op = binary_opening(h_m).to_host()
    var g_op = binary_opening[gpu=True](g_m).to_host()
    var h_cl = binary_closing(h_m).to_host()
    var g_cl = binary_closing[gpu=True](g_m).to_host()
    for i in range(16):
        assert_almost_equal(g_op[i], h_op[i], atol=1e-6)
        assert_almost_equal(g_cl[i], h_cl[i], atol=1e-6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
