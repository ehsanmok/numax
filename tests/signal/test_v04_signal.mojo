"""Tests for v0.4 signal additions: `bessel` filter design (`phase`/`delay`/
`mag`), `deconvolve`, `find_peaks_cwt`, and `Dynamic` `rfft`-backed
`fftconvolve`."""

from std.math import exp
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from layout.layout import row_major
from numax.core.tensor import Dynamic, Static, _dyn_shape
from numax.signal import (
    MODE_FULL,
    MODE_SAME,
    MODE_VALID,
    OUTPUT_SOS,
    bessel,
    convolve,
    deconvolve,
    fftconvolve,
    find_peaks_cwt,
)


def test_bessel_norms_match_scipy() raises:
    # SciPy reference: bessel(3, 0.3, btype='low', norm=...)
    var bp = bessel[DType.float64, 3](0.3, btype="lowpass", norm="phase")
    var pbh = bp.b.to_host()
    var pah = bp.a.to_host()
    assert_almost_equal(pbh[0], 0.04391562, atol=1e-6)
    assert_almost_equal(pbh[1], 0.13174685, atol=1e-6)
    assert_almost_equal(pah[0], 1.0, atol=1e-10)
    assert_almost_equal(pah[1], -1.06319, atol=1e-5)
    assert_almost_equal(pah[2], 0.50361128, atol=1e-5)
    assert_almost_equal(pah[3], -0.08909635, atol=1e-5)

    var bd = bessel[DType.float64, 3](0.3, btype="lowpass", norm="delay")
    var dbh = bd.b.to_host()
    var dah = bd.a.to_host()
    assert_almost_equal(dbh[0], 0.19970747, atol=1e-6)
    assert_almost_equal(dah[1], 0.38142972, atol=1e-5)
    assert_almost_equal(dah[2], 0.20142212, atol=1e-5)
    assert_almost_equal(dah[3], 0.01480792, atol=1e-5)

    var bm = bessel[DType.float64, 3](0.3, btype="lowpass", norm="mag")
    var mbh = bm.b.to_host()
    var mah = bm.a.to_host()
    assert_almost_equal(mbh[0], 0.08387716, atol=1e-6)
    assert_almost_equal(mah[1], -0.54398558, atol=1e-5)
    assert_almost_equal(mah[2], 0.25055942, atol=1e-5)
    assert_almost_equal(mah[3], -0.0355566, atol=1e-5)

    # Bandpass + SOS output works cleanly too.
    var sos = bessel[DType.float64, 2, OUTPUT_SOS](
        (0.2, 0.5), btype="bandpass", norm="phase"
    )
    assert_equal(sos.dim_at(0), 2)
    assert_equal(sos.dim_at(1), 6)


def test_deconvolve() raises:
    var orig = Static[DType.float64, 4]([1.0, 0.0, 2.0, -1.0])
    var div = Static[DType.float64, 3]([2.0, 1.0, 0.5])
    var conv = convolve(orig, div)
    var q, r = deconvolve(conv, div).unpack()
    var qh = q.to_host()
    var rh = r.to_host()
    assert_equal(q.size(), 4)
    for i in range(4):
        assert_almost_equal(qh[i], orig.to_host()[i], atol=1e-12)
    for i in range(r.size()):
        assert_almost_equal(rh[i], 0.0, atol=1e-12)


def test_find_peaks_cwt() raises:
    var vals = List[Float64](capacity=100)
    for i in range(100):
        var t = Float64(i)
        var y = 3.0 * exp(-((t - 25.0) ** 2) / 18.0) + 5.0 * exp(
            -((t - 70.0) ** 2) / 25.0
        )
        vals.append(y)
    var sig = Static[DType.float64, 100](vals^)
    var widths: List[Float64] = [2.0, 3.0, 4.0, 5.0, 6.0]
    var peaks = find_peaks_cwt(sig, widths, min_snr=1.5)
    var ph = peaks.to_host()
    assert_equal(peaks.size(), 2)
    assert_true(abs(Int(ph[0]) - 25) <= 2)
    assert_true(abs(Int(ph[1]) - 70) <= 2)


def test_dynamic_rfft_fftconvolve() raises:
    var a_vals: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var b_vals: List[Float64] = [0.5, -1.0, 2.0]
    var a_stat = Static[DType.float64, 6](a_vals.copy())
    var b_stat = Static[DType.float64, 3](b_vals.copy())
    var a_dyn = Dynamic[DType.float64, 1](row_major(_dyn_shape[1](6)))
    a_dyn.copy_from_host(a_vals^)
    var b_dyn = Dynamic[DType.float64, 1](row_major(_dyn_shape[1](3)))
    b_dyn.copy_from_host(b_vals^)

    var ref_full = convolve[mode=MODE_FULL](a_stat, b_stat).to_host()
    var got_full = fftconvolve[mode=MODE_FULL](a_dyn, b_dyn).to_host()
    assert_equal(len(got_full), 8)
    for i in range(8):
        assert_almost_equal(got_full[i], ref_full[i], atol=1e-11)

    var ref_same = convolve[mode=MODE_SAME](a_stat, b_stat).to_host()
    var got_same = fftconvolve[mode=MODE_SAME](a_dyn, b_dyn).to_host()
    assert_equal(len(got_same), 6)
    for i in range(6):
        assert_almost_equal(got_same[i], ref_same[i], atol=1e-11)

    var ref_val = convolve[mode=MODE_VALID](a_stat, b_stat).to_host()
    var got_val = fftconvolve[mode=MODE_VALID](a_dyn, b_dyn).to_host()
    assert_equal(len(got_val), 4)
    for i in range(4):
        assert_almost_equal(got_val[i], ref_val[i], atol=1e-11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
