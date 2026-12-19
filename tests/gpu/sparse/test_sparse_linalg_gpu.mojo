"""GPU tests for `numax.sparse.linalg` Krylov solvers (`cg`, `bicgstab`,
`gmres`) running natively on GPU-resident `CSRMatrix` and `Dynamic` tensors."""

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Dynamic, _dyn_shape
from numax.sparse import bicgstab, cg, gmres, spdiags, spmv


def test_krylov_solvers_on_gpu() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    var n = 64
    var main_d = List[Float32](length=n, fill=Float32(4.0))
    var off_d = List[Float32](length=n - 1, fill=Float32(-1.0))
    var diags = List[List[Float32]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    var a_h = spdiags[DType.float32](diags, offsets, n, n, cpu)
    var a_g = a_h.to(gpu)

    var x_vals = List[Float32](capacity=n)
    for i in range(n):
        x_vals.append(Float32((i % 9) - 4) * Float32(0.25) + Float32(0.5))
    var x_true_h = Dynamic[DType.float32, 1](
        row_major(_dyn_shape[1](n)), x_vals^, cpu
    )
    var x_true_g = x_true_h.to(gpu)
    var b_g = spmv(a_g, x_true_g)

    var res_cg = cg(a_g, b_g, tol=1e-5, jacobi=True)
    assert_true(res_cg.converged)
    assert_true(not res_cg.x.on_host())
    var x_cg_h = res_cg.x.to_host()
    for i in range(n):
        assert_almost_equal(x_cg_h[i], x_true_h[i], atol=1e-3)

    var res_bi = bicgstab(a_g, b_g, tol=1e-5)
    assert_true(res_bi.converged)
    var x_bi_h = res_bi.x.to_host()
    for i in range(n):
        assert_almost_equal(x_bi_h[i], x_true_h[i], atol=1e-3)

    var res_gm = gmres(a_g, b_g, tol=1e-5, restart=20)
    assert_true(res_gm.converged)
    var x_gm_h = res_gm.x.to_host()
    for i in range(n):
        assert_almost_equal(x_gm_h[i], x_true_h[i], atol=1e-3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
