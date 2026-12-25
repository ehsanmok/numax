"""The device factorizations keep `float32`'s precision on matrices that are
not diagonally dominant.

`linalg.matmul` may multiply `float32` with ten mantissa bits (TF32), and a
blocked factorization that updates its trailing matrix that way returns
answers with two or three digits. A dominant diagonal hides it, so these use
random matrices, and measure against `float64` on the host.
"""

from std.math import sqrt

from layout.layout import row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_true

from numax.core.tensor import Dynamic, Static, _dyn_shape
from numax.linalg import (
    cholesky,
    eigh,
    einsum,
    inner,
    matmul,
    qr_factor,
    solve,
    svd,
)
from numax.linalg.blas import _precise_product

comptime f32 = DType.float32
comptime f64 = DType.float64


def _random(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    var state = UInt64(seed)
    var values = List[Float32](capacity=rows * cols)
    for _ in range(rows * cols):
        state = state * 6364136223846793005 + 1442695040888963407
        values.append(Float32(Int(state >> 40)) / Float32(1 << 24) - 0.5)
    return values^


def _matrix[
    dtype: DType
](
    values: List[Scalar[dtype]], rows: Int, cols: Int, ctx: DeviceContext
) raises -> Dynamic[dtype, 2]:
    return Dynamic[dtype, 2](
        row_major(_dyn_shape[2](rows, cols)), values.copy(), ctx
    )


def _product(
    a: List[Float64], b: List[Float64], m: Int, k: Int, n: Int
) raises -> List[Float64]:
    var cpu = DeviceContext.cpu()
    return matmul(
        _matrix[f64](a, m, k, cpu), _matrix[f64](b, k, n, cpu)
    ).to_host()


def _transposed(a: List[Float64], m: Int, n: Int) -> List[Float64]:
    var out = List[Float64](length=m * n, fill=0.0)
    for i in range(m):
        for j in range(n):
            out[j * m + i] = a[i * n + j]
    return out^


def _identity(n: Int) -> List[Float64]:
    var out = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        out[i * n + i] = 1.0
    return out^


def _norm(a: List[Float64]) -> Float64:
    var total = 0.0
    for i in range(len(a)):
        total += a[i] * a[i]
    return sqrt(total)


def _distance(a: List[Float64], b: List[Float64]) -> Float64:
    """`||a - b|| / ||b||`."""
    var total = 0.0
    for i in range(len(a)):
        total += (a[i] - b[i]) ** 2
    return sqrt(total) / _norm(b)


def _wide(a: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(a))
    for i in range(len(a)):
        out.append(Float64(a[i]))
    return out^


def test_internal_product_is_float32_precise() raises:
    var gpu = DeviceContext()
    for shape in [(200, 32, 200), (64, 300, 5), (33, 17, 1), (1, 300, 200)]:
        var m = shape[0]
        var k = shape[1]
        var n = shape[2]
        var a = _random(m, k, 1)
        var b = _random(k, n, 2)
        var got = _precise_product[gpu=True](
            _matrix[f32](a, m, k, gpu), _matrix[f32](b, k, n, gpu)
        ).to_host[f64]()
        assert_true(
            _distance(got, _product(_wide(a), _wide(b), m, k, n)) < 2e-6
        )


def test_use_tf32_false_reaches_every_product() raises:
    var gpu = DeviceContext()
    comptime n = 200
    var a = _random(n, n, 1)
    var b = _random(n, n, 2)
    var exact = _product(_wide(a), _wide(b), n, n, n)
    var x = _matrix[f32](a, n, n, gpu)
    var y = _matrix[f32](b, n, n, gpu)
    var sx = Static[f32, n, n](a.copy(), gpu)
    var sy = Static[f32, n, n](b.copy(), gpu)
    var bt = _transposed(_wide(b), n, n)

    def check(got: List[Float64], want: List[Float64]) raises:
        # TF32 leaves 2.6e-4 here, the split 2.1e-6 a product.
        assert_true(_distance(got, want) < 1e-5)

    check(matmul[use_tf32=False](x, y).to_host[f64](), exact)
    check(matmul[gpu=True, use_tf32=False](x, y).to_host[f64](), exact)
    check(matmul[use_tf32=False](sx, sy).to_host[f64](), exact)
    check(matmul[gpu=True, use_tf32=False](sx, sy).to_host[f64](), exact)
    check(einsum[2, use_tf32=False]("ij,jk->ik", x, y).to_host[f64](), exact)
    check(
        einsum["ij,jk->ik", 2, use_tf32=False](x, y).to_host[f64](),
        exact,
    )
    check(
        inner[gpu=True, use_tf32=False](sx, sy).to_host[f64](),
        _product(_wide(a), bt, n, n, n),
    )
    # The third operand contracts at the same precision as the first two.
    check(
        einsum["ij,jk,kl->il", 2, use_tf32=False](x, y, x).to_host[f64](),
        _product(exact, _wide(a), n, n, n),
    )


def test_lu_and_solve_are_backward_stable() raises:
    var gpu = DeviceContext()
    # Past 768, so the panel swaps rows four batched columns a thread.
    var n = 900
    var a = _random(n, n, 3)
    var b = _random(n, 1, 4)
    var x = solve[gpu=True](
        _matrix[f32](a, n, n, gpu),
        Dynamic[f32, 1](row_major(_dyn_shape[1](n)), b.copy(), gpu),
    ).to_host[f64]()
    var back = _product(_wide(a), x, n, n, 1)
    var off = _distance(back, _wide(b)) * _norm(_wide(b))
    # Backward error, which conditioning does not excuse.
    assert_true(off / (_norm(_wide(a)) * _norm(x)) < 1e-6)


def test_cholesky_reproduces_its_matrix() raises:
    var gpu = DeviceContext()
    var n = 300
    var g = _wide(_random(n, n, 5))
    var gram = _product(g, _transposed(g, n, n), n, n, n)
    var spd = List[Float32](capacity=n * n)
    for i in range(n * n):
        spd.append(Float32(gram[i]))
        if i % (n + 1) == 0:
            spd[i] += 0.1
    var l = cholesky[gpu=True](_matrix[f32](spd, n, n, gpu)).to_host[f64]()
    var back = _product(l, _transposed(l, n, n), n, n, n)
    assert_true(_distance(back, _wide(spd)) < 1e-6)
    # A diagonal block too wide for threadgroup memory is factored in place.
    l = cholesky[gpu=True, block=100](_matrix[f32](spd, n, n, gpu)).to_host[
        f64
    ]()
    back = _product(l, _transposed(l, n, n), n, n, n)
    assert_true(_distance(back, _wide(spd)) < 1e-6)


def test_qr_is_orthogonal() raises:
    var gpu = DeviceContext()
    var n = 300
    var a = _random(n, n, 6)
    var factor = qr_factor[gpu=True](_matrix[f32](a, n, n, gpu))
    var q = factor.q().to_host[f64]()
    var r = factor.r().to_host[f64]()
    assert_true(
        _distance(_product(_transposed(q, n, n), q, n, n, n), _identity(n))
        < 5e-5
    )
    assert_true(_distance(_product(q, r, n, n, n), _wide(a)) < 5e-5)


def test_eigh_and_svd_reproduce_their_matrix() raises:
    var gpu = DeviceContext()
    var n = 200
    var a = _random(n, n, 7)
    var sym = List[Float32](capacity=n * n)
    for i in range(n):
        for j in range(n):
            sym.append(a[i * n + j] + a[j * n + i])

    var e = eigh[gpu=True](_matrix[f32](sym, n, n, gpu))
    var v = e.vectors.to_host[f64]()
    var w = e.values.to_host[f64]()
    var scaled = v.copy()
    for i in range(n):
        for j in range(n):
            scaled[i * n + j] *= w[j]
    var back = _product(scaled, _transposed(v, n, n), n, n, n)
    assert_true(_distance(back, _wide(sym)) < 5e-5)

    var f = svd[gpu=True](_matrix[f32](a, n, n, gpu))
    var u = f.u.to_host[f64]()
    var s = f.s.to_host[f64]()
    var vt = _transposed(f.v.to_host[f64](), n, n)
    for i in range(n):
        for j in range(n):
            u[i * n + j] *= s[j]
    assert_true(_distance(_product(u, vt, n, n, n), _wide(a)) < 5e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
