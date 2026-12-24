"""`lu`'s `(P, L, U)` at `gpu=True`, against the host, at `float32`: the
split, the permutation replay and the scatter are device launches over the
device factorization, and `P @ L @ U` reconstructs the input."""

from std.testing import TestSuite, assert_almost_equal, assert_false

from max.gpu.host import DeviceContext

from numax.core.tensor import Static
from numax.linalg import lu, matmul

comptime f32 = DType.float32
comptime n = 48


def _a(ctx: DeviceContext.Optional) raises -> Static[f32, n, n]:
    # Pseudo-random, so it has full rank: the factors of a rank-deficient
    # matrix end in rounding noise that no two devices share.
    var state = UInt64(1)
    var values = List[Scalar[f32]](capacity=n * n)
    for _ in range(n * n):
        state = state * 6364136223846793005 + 1442695040888963407
        values.append(Float32(Int(state >> 40)) / Float32(1 << 24) - 0.5)
    return Static[f32, n, n](values^, ctx)


def _close(
    got: List[Scalar[f32]], want: List[Scalar[f32]], atol: Float64
) raises:
    for i in range(len(want)):
        assert_almost_equal(got[i], want[i], atol=atol)


def test_lu_on_the_device_matches_the_host() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()
    var d = lu[gpu=True](_a(gpu))
    var h = lu[block=16](_a(cpu))
    assert_false(d.p.on_host())
    _close(d.p.to_host(), h.p.to_host(), 0.0)
    _close(d.l.to_host(), h.l.to_host(), 1e-4)
    _close(d.u.to_host(), h.u.to_host(), 1e-4)
    # Multiplied on the host: the device's own `matmul` may be TF32.
    var pl = matmul(
        Static[f32, n, n](d.p.to_host(), cpu),
        Static[f32, n, n](d.l.to_host(), cpu),
    )
    var back = matmul(pl, Static[f32, n, n](d.u.to_host(), cpu)).to_host()
    _close(back, _a(cpu).to_host(), 1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
