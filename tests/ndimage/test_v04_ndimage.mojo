"""Tests for v0.4 ndimage additions: `affine_transform`, `rotate`,
`binary_opening`, `binary_closing`, `binary_fill_holes`, `grey_erosion`,
`grey_dilation`, `sum_labels`, `center_of_mass`, `find_objects`, and per-axis
`sigma`/`size` filter overloads."""

from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Static
from numax.ndimage import (
    affine_transform,
    binary_closing,
    binary_fill_holes,
    binary_opening,
    center_of_mass,
    find_objects,
    gaussian_filter,
    grey_dilation,
    grey_erosion,
    label,
    maximum_filter,
    median_filter,
    minimum_filter,
    rotate,
    sum_labels,
    uniform_filter,
)


def test_affine_and_rotate() raises:
    var vals = List[Float64](capacity=16)
    for i in range(16):
        vals.append(Float64(i))
    var img = Static[DType.float64, 4, 4](vals^)

    # rotate 90 deg (order=1, reshape=False) matches SciPy exactly:
    # [[3, 7, 11, 15], [2, 6, 10, 14], [1, 5, 9, 13], [0, 4, 8, 12]]
    var r90 = rotate(img, 90.0, reshape=False, order=1)
    var rh = r90.to_host()
    assert_almost_equal(rh[0], 3.0, atol=1e-10)
    assert_almost_equal(rh[3], 15.0, atol=1e-10)
    assert_almost_equal(rh[12], 0.0, atol=1e-10)
    assert_almost_equal(rh[15], 12.0, atol=1e-10)

    # rotate 45 deg with reshape=True expands the bounding box.
    var r45 = rotate(img, 45.0, reshape=True, order=1)
    assert_true(r45.dim_at(0) > 4)
    assert_true(r45.dim_at(1) > 4)

    # affine_transform with flip matrix [[0, 1], [1, 0]] transposes the image.
    var mat = Static[DType.float64, 2, 2]([0.0, 1.0, 1.0, 0.0])
    var tr = affine_transform(img, mat, order=1)
    var th = tr.to_host()
    for r in range(4):
        for c in range(4):
            assert_almost_equal(th[r * 4 + c], Float64(c * 4 + r), atol=1e-10)


def test_morphology_v04() raises:
    # 5x5 binary ring with a 1-pixel hole at (2, 2).
    var ring = Static[DType.float64, 5, 5](
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    var filled = binary_fill_holes(ring)
    var fh = filled.to_host()
    assert_almost_equal(fh[12], 1.0, atol=1e-12)
    assert_almost_equal(fh[0], 0.0, atol=1e-12)

    # binary_closing also bridges the single-pixel hole; binary_opening removes
    # an isolated foreground pixel.
    var closed = binary_closing(ring)
    assert_almost_equal(closed.to_host()[12], 1.0, atol=1e-12)

    var dot = Static[DType.float64, 5, 5](
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    var opened = binary_opening(dot)
    assert_almost_equal(opened.to_host()[12], 0.0, atol=1e-12)

    # grey_erosion / grey_dilation agree with minimum_filter / maximum_filter.
    var g = Static[DType.float64, 3, 3](
        [1.0, 2.0, 3.0, 4.0, 9.0, 6.0, 7.0, 8.0, 5.0]
    )
    var ge = grey_erosion(g, size=3)
    var gd = grey_dilation(g, size=3)
    assert_almost_equal(ge.to_host()[4], 1.0, atol=1e-12)
    assert_almost_equal(gd.to_host()[4], 9.0, atol=1e-12)


def test_measurements_and_per_axis_filters() raises:
    var mask = Static[DType.float64, 4, 4](
        [
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
        ]
    )
    var weights = Static[DType.float64, 4, 4](
        [
            1.0,
            2.0,
            0.0,
            0.0,
            3.0,
            4.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            5.0,
            0.0,
            0.0,
            10.0,
            5.0,
        ]
    )
    var lab = label(mask)
    assert_equal(lab.num_features, 2)

    var sums = sum_labels(weights, lab.labels)
    var sh = sums.to_host()
    assert_equal(sums.size(), 2)
    assert_almost_equal(sh[0], 10.0, atol=1e-12)
    assert_almost_equal(sh[1], 20.0, atol=1e-12)

    var com_all = center_of_mass(mask)
    var cah = com_all.to_host()
    assert_equal(com_all.size(), 2)
    # 7 foreground pixels: rows (0+0+1+1+2+3+3)/7 = 10/7, cols (0+1+0+1+3+2+3)/7 = 10/7.
    assert_almost_equal(cah[0], 10.0 / 7.0, atol=1e-10)
    assert_almost_equal(cah[1], 10.0 / 7.0, atol=1e-10)

    var com_lab = center_of_mass(weights, lab.labels)
    var clh = com_lab.to_host()
    # Label 1: rows (0*1+0*2+1*3+1*4)/10 = 0.7, cols (0*1+1*2+0*3+1*4)/10 = 0.6.
    assert_almost_equal(clh[0], 0.7, atol=1e-10)
    assert_almost_equal(clh[1], 0.6, atol=1e-10)

    var boxes = find_objects(lab.labels)
    assert_equal(len(boxes), 2)
    assert_true(boxes[0].present)
    assert_equal(boxes[0].starts[0], 0)
    assert_equal(boxes[0].stops[0], 2)
    assert_equal(boxes[0].starts[1], 0)
    assert_equal(boxes[0].stops[1], 2)
    assert_equal(boxes[1].starts[0], 2)
    assert_equal(boxes[1].stops[0], 4)
    assert_equal(boxes[1].starts[1], 2)
    assert_equal(boxes[1].stops[1], 4)

    # Per-axis sigma & size list overloads.
    var sigmas: List[Float64] = [0.0, 1.0]
    var gf = gaussian_filter(weights, sigmas)
    assert_equal(gf.dim_at(0), 4)
    var sizes: List[Int] = [1, 3]
    var uf = uniform_filter(weights, sizes)
    var mf = median_filter(weights, sizes)
    var mnf = minimum_filter(weights, sizes)
    var mxf = maximum_filter(weights, sizes)
    assert_equal(uf.dim_at(1), 4)
    assert_equal(mf.dim_at(1), 4)
    assert_equal(mnf.dim_at(1), 4)
    assert_equal(mxf.dim_at(1), 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
