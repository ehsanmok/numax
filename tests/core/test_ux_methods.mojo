"""Tests for M1.2 fluent Tensor methods, indexing extensions, and Mojo 1.3.0
move-only tuple unpacking across decompositions and `broadcast_arrays`."""

from max.gpu.host import DeviceContext
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import (
    Dynamic,
    Static,
    broadcast_arrays,
    put_mask,
    set_at,
    slice,
    zeros,
    zeros_dyn,
)
from numax.linalg import eigh, lu, matmul, qr, svd

comptime f64 = DType.float64
comptime f32 = DType.float32


def test_fluent_transforms_and_reductions() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[f64, 2, 3]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ctx)

    assert_almost_equal(a.sum(), 21.0, atol=1e-12)
    assert_almost_equal(a.mean(), 3.5, atol=1e-12)
    assert_almost_equal(a.min(), 1.0, atol=1e-12)
    assert_almost_equal(a.max(), 6.0, atol=1e-12)
    assert_equal(a.argmin(), 0)
    assert_equal(a.argmax(), 5)
    assert_true(a.all())
    assert_true(a.any())
    assert_almost_equal(a.norm(), (91.0) ** 0.5, atol=1e-12)

    var at = a.T()
    assert_equal(at.dim_at(0), 3)
    assert_equal(at.dim_at(1), 2)
    assert_almost_equal(at[0, 1], 4.0, atol=1e-12)
    assert_almost_equal(at[2, 0], 3.0, atol=1e-12)

    var flat = a.flatten()
    assert_equal(flat.size(), 6)
    assert_almost_equal(flat[4], 5.0, atol=1e-12)

    var c = a.copy()
    c.fill(7.0)
    assert_almost_equal(c.sum(), 42.0, atol=1e-12)
    assert_almost_equal(a[0, 0], 1.0, atol=1e-12)

    var af32 = a.astype[f32]()
    assert_almost_equal(af32.sum(), Float32(21.0), atol=1e-5)

    var z = zeros[f64, 4](ctx)
    assert_true(not z.all())
    assert_true(not z.any())
    z[2] = 3.0
    assert_true(not z.all())
    assert_true(z.any())


def test_row_col_step_slicing_and_scatter() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[f64, 3, 4](
        [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
        ],
        ctx,
    )
    var r1 = a[1, :]
    assert_equal(r1.size(), 4)
    var r1_h = r1.to_host()
    assert_almost_equal(r1_h[0], 5.0, atol=1e-12)
    assert_almost_equal(r1_h[3], 8.0, atol=1e-12)

    var c2 = a[:, 2]
    assert_equal(c2.size(), 3)
    assert_almost_equal(c2[0], 3.0, atol=1e-12)
    assert_almost_equal(c2[1], 7.0, atol=1e-12)
    assert_almost_equal(c2[2], 11.0, atol=1e-12)

    var rev = slice(a, Slice(None, None, -1))
    assert_equal(rev.dim_at(0), 3)
    assert_almost_equal(rev[0, 0], 9.0, atol=1e-12)
    assert_almost_equal(rev[2, 3], 4.0, atol=1e-12)

    var v = Static[f64, 5]([10.0, 20.0, 30.0, 40.0, 50.0], ctx)
    var vrev = v.step_slice(Slice(None, None, -2))
    assert_equal(vrev.size(), 3)
    assert_almost_equal(vrev[0], 50.0, atol=1e-12)
    assert_almost_equal(vrev[1], 30.0, atol=1e-12)
    assert_almost_equal(vrev[2], 10.0, atol=1e-12)

    var mask = Static[DType.bool, 5]([True, False, True, False, True], ctx)
    put_mask(v, mask, -1.0)
    assert_almost_equal(v[0], -1.0, atol=1e-12)
    assert_almost_equal(v[1], 20.0, atol=1e-12)
    assert_almost_equal(v[4], -1.0, atol=1e-12)

    var idx = Static[DType.int32, 2]([1, -1], ctx)
    var new_vals = Static[f64, 2]([99.0, 77.0], ctx)
    set_at(v, idx, new_vals)
    assert_almost_equal(v[1], 99.0, atol=1e-12)
    assert_almost_equal(v[4], 77.0, atol=1e-12)


def test_broadcast_arrays_and_tuple_unpacking() raises:
    var ctx = DeviceContext.cpu()
    var col = Static[f64, 3, 1]([1.0, 2.0, 3.0], ctx)
    var row = Static[f64, 1, 4]([10.0, 20.0, 30.0, 40.0], ctx)
    var ba, bb = broadcast_arrays(col, row)
    assert_equal(ba.dim_at(0), 3)
    assert_equal(ba.dim_at(1), 4)
    assert_equal(bb.dim_at(0), 3)
    assert_equal(bb.dim_at(1), 4)
    assert_almost_equal(ba[2, 3], 3.0, atol=1e-12)
    assert_almost_equal(bb[2, 3], 40.0, atol=1e-12)

    # QR direct tuple unpacking (static and dynamic)
    var m = Static[f64, 3, 2]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ctx)
    var q, r = qr(m)
    var qr_prod = matmul(q, r)
    for i in range(6):
        assert_almost_equal(qr_prod[i], m[i], atol=1e-11)

    var md = zeros_dyn[f64, 2](3, 2, ctx=ctx)
    md.copy_from_host([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    var qd, rd = qr(md)
    var qrd = matmul(qd, rd)
    for i in range(6):
        assert_almost_equal(qrd[i], md[i], atol=1e-11)

    # LU / Eigh / SVD .unpack() tuple destructuring
    var s = Static[f64, 3, 3](
        [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0], ctx
    )
    var p, l, u = lu(s).unpack()
    var plu = matmul(p, matmul(l, u))
    for i in range(9):
        assert_almost_equal(plu[i], s[i], atol=1e-11)

    var w, v = eigh(s).unpack()
    assert_equal(w.size(), 3)
    assert_equal(v.dim_at(0), 3)

    var su, ss, sv = svd(s).unpack()
    assert_equal(ss.size(), 3)
    assert_equal(su.dim_at(0), 3)
    assert_equal(sv.dim_at(0), 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
