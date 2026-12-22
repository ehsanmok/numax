"""Tests for the seams out of `Tensor`: `to_array`/`to_tensor` between
numax's two arrays, `view`/`from_tile` between owned storage and a borrowed
one, and `as_dynamic`/`as_static` between a shape the compiler can see and
one it cannot.

`Tensor` carries shape and device; `Array[T, n]` carries the `FloatLike`
conformer. Nothing composed across them before these two existed, so what
is checked here is the composition itself: a tensor factored by
`numax.linalg` and lowered back, and a lift at `Dual` that still
differentiates.
"""

from std.collections import Array
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from max.gpu.host import DeviceContext

from layout import Coord
from layout.layout import row_major
from linalg.matmul import matmul as max_matmul
from nn.reshape import reshape as nn_reshape
from std.utils import IndexList

from numax import Compensated, Complex, Dual, Gradient, Interval
from numax.core.tensor import (
    Dynamic,
    Static,
    Tensor,
    asarray,
    eye,
    to_array,
    to_tensor,
    zeros,
    zeros_dyn,
)
from numax.linalg import cholesky, det
from numax.core.functional import map_strided
from numax.linalg import matmul

comptime dtype = DType.float64
comptime P = Scalar[dtype]


def _matrix() raises -> Static[dtype, 2, 2]:
    """`[[4, 2], [2, 3]]` -- symmetric positive definite, so it has a
    Cholesky factor and a determinant of 8."""
    var ctx = DeviceContext.cpu()
    var values = List[Scalar[dtype]](capacity=4)
    for v in [4.0, 2.0, 2.0, 3.0]:
        values.append(Scalar[dtype](v))
    return Static[dtype, 2, 2](values^, ctx)


def test_rank_1_round_trips() raises:
    var ctx = DeviceContext.cpu()
    var values = List[Scalar[dtype]](capacity=3)
    for v in [1.5, -2.0, 0.25]:
        values.append(Scalar[dtype](v))
    var xs = Static[dtype, 3](values^, ctx)

    var lifted = to_array[P](xs)
    var back = to_tensor[dtype, 3](lifted, ctx)
    for i in range(3):
        assert_almost_equal(back[i], xs[i])


def test_rank_2_round_trips_row_major() raises:
    var ctx = DeviceContext.cpu()
    var a = _matrix()
    var back = to_tensor[dtype, 2, 2](to_array[P](a), ctx)
    for i in range(4):
        assert_almost_equal(back[i], a[i])


def test_a_tensor_can_be_factored_and_lowered_back() raises:
    # The composition the seam exists for: a tensor goes into numax.linalg
    # and the factor comes back as a tensor.
    var ctx = DeviceContext.cpu()
    var a = _matrix()
    var lower = cholesky[P, 2](to_array[P](a))
    var factor = to_tensor[dtype, 2, 2](lower, ctx)

    # L is lower triangular with L[0,0] = 2, and L @ L.T == A.
    assert_almost_equal(factor[0], Scalar[dtype](2.0))
    assert_almost_equal(factor[1], Scalar[dtype](0.0))
    assert_almost_equal(factor[2], Scalar[dtype](1.0))
    assert_almost_equal(
        factor[3] * factor[3] + factor[2] * factor[2], Scalar[dtype](3.0)
    )


def test_the_identity_lifts_to_a_determinant_of_one() raises:
    var ctx = DeviceContext.cpu()
    var i3 = eye[3](ctx)
    assert_almost_equal(det[P, 3](to_array[P](i3)), Scalar[dtype](1.0))


def test_lifting_at_dual_still_differentiates() raises:
    # `to_array` lifts through `T.constant`, so a Dual arrives with a zero
    # derivative and the caller seeds the one it wants. Seeding A[0,0] and
    # differentiating det gives the cofactor, which is 3 for this matrix.
    var a = _matrix()
    var lifted = to_array[Dual[P]](a)
    lifted[0] = Dual[P](P(4.0), P(1.0))
    assert_almost_equal(det[Dual[P], 2](lifted).deriv, Scalar[dtype](3.0))


def _cholesky_at[eps: Float64]() raises -> Array[P, 4]:
    """The Cholesky factor of `[[4 + eps, 2], [2, 3]]` at `Plain` -- the
    finite-difference reference for the `Dual` lowering below."""
    var perturbed = to_array[P](_matrix())
    perturbed[0] = P(4.0 + eps)
    return cholesky[P, 2](perturbed)


def test_lowering_a_dual_cholesky_matches_a_finite_difference() raises:
    # The composition the Dual overload exists for: one factorization
    # carries the factor and its derivative, and both come back as tensors.
    var ctx = DeviceContext.cpu()
    var seeded = to_array[Dual[P]](_matrix())
    seeded[0] = Dual[P](P(4.0), P(1.0))

    var lowered = to_tensor[dtype, 2, 2](cholesky[Dual[P], 2](seeded), ctx)
    var value = lowered[0].to_host()
    var deriv = lowered[1].to_host()

    comptime h = 1e-6
    var plain = _cholesky_at[0.0]()
    var up = _cholesky_at[h]()
    var down = _cholesky_at[-h]()
    for i in range(4):
        assert_almost_equal(value[i], plain[i])
        var central = (up[i] - down[i]) / Scalar[dtype](2.0 * h)
        assert_almost_equal(deriv[i], central, atol=1e-8)


def test_lowering_a_gradient_pins_the_partial_order() raises:
    # The partials are rank 1 in (variable, element) row-major order, so
    # variable j's whole gradient is the contiguous run at j * n.
    var ctx = DeviceContext.cpu()
    var lifted = to_array[Gradient[P, 2]](_matrix())
    lifted[0] = Gradient[P, 2].variable(4.0, 0)
    lifted[3] = Gradient[P, 2].variable(3.0, 1)

    var lowered = to_tensor[dtype, 2, 2, 2](lifted, ctx)
    var value = lowered[0].to_host()
    var partials = lowered[1].to_host()

    assert_equal(len(partials), 8)
    for i in range(4):
        assert_almost_equal(value[i], _matrix()[i])

    # d/dA[0,0] and d/dA[1,1] of the element itself: one at its own seat,
    # zero everywhere else, which is what pins the (variable, element) order
    # rather than an (element, variable) one.
    assert_almost_equal(partials[0], Scalar[dtype](1.0))
    assert_almost_equal(partials[3], Scalar[dtype](0.0))
    assert_almost_equal(partials[4], Scalar[dtype](0.0))
    assert_almost_equal(partials[7], Scalar[dtype](1.0))


def test_lowering_a_gradient_det_carries_both_cofactors() raises:
    # det([[a, 2], [2, b]]) = a b - 4, so the gradient is (b, a) = (3, 4).
    var ctx = DeviceContext.cpu()
    var lifted = to_array[Gradient[P, 2]](_matrix())
    lifted[0] = Gradient[P, 2].variable(4.0, 0)
    lifted[3] = Gradient[P, 2].variable(3.0, 1)

    var one = Array[Gradient[P, 2], 1](fill=det[Gradient[P, 2], 2](lifted))
    var lowered = to_tensor[dtype, 2, 1](one, ctx)
    var value = lowered[0].to_host()
    var partials = lowered[1].to_host()

    assert_almost_equal(value[0], Scalar[dtype](8.0))
    assert_almost_equal(partials[0], Scalar[dtype](3.0))
    assert_almost_equal(partials[1], Scalar[dtype](4.0))


def test_lifted_values_match_the_source_elements() raises:
    var a = _matrix()
    var lifted = to_array[P](a)
    for i in range(4):
        assert_almost_equal(lifted[i], a[i])


def test_from_tile_round_trips_the_elements() raises:
    var a = _matrix()
    var back = Static[dtype, 2, 2].from_tile(a.tile(), a.context())
    for i in range(4):
        assert_almost_equal(back[i], a[i])


def test_from_tile_copies_rather_than_aliases() raises:
    var a = _matrix()
    var back = Static[dtype, 2, 2].from_tile(a.tile(), a.context())
    var v = a.tile()
    v[0, 0] = 99.0
    assert_almost_equal(a[0], Scalar[dtype](99.0))
    assert_almost_equal(back[0], Scalar[dtype](4.0))


def test_widening_a_shape_and_naming_it_again_is_the_identity() raises:
    var a = _matrix()
    var elements = a.to_host()

    var widened = a^.as_dynamic()
    assert_equal(widened.dim_at(0), 2)
    assert_equal(widened.dim_at(1), 2)

    var narrowed = widened^.as_static[2, 2]()
    assert_equal(narrowed.num_elements, 4)
    for i in range(4):
        assert_equal(narrowed[i], elements[i])


def test_naming_the_wrong_shape_raises_rather_than_reading_past_the_end() raises:
    var ctx = DeviceContext.cpu()
    var a = zeros_dyn[dtype, 2](2, 3, ctx=ctx)
    var raised = False
    try:
        _ = a^.as_static[3, 2]()
    except:
        raised = True
    assert_true(raised)


def test_a_named_run_time_shape_matches_the_static_tensor_element_for_element() raises:
    var ctx = DeviceContext.cpu()
    var built_dynamic = zeros_dyn[dtype, 2](2, 3, ctx=ctx)
    var built_static = zeros[dtype, 2, 3](ctx)
    for i in range(6):
        built_dynamic[i] = Scalar[dtype](i) * 0.5
        built_static[i] = Scalar[dtype](i) * 0.5

    var named = built_dynamic^.as_static[2, 3]()
    var from_named = named.tile()
    var from_static = built_static.tile()
    for r in range(2):
        for c in range(3):
            assert_equal(from_named[r, c], from_static[r, c])


def test_a_rank_3_tensor_lifts_and_lowers() raises:
    # The case the old rank-1-and-square pair of overloads could not
    # express at all: an Array is flat, so only the element count matters.
    var ctx = DeviceContext.cpu()
    var a = zeros[dtype, 2, 3, 2](ctx)
    for i in range(12):
        a[i] = Scalar[dtype](i) - 3.0

    var back = to_tensor[dtype, 2, 3, 2](to_array[P](a), ctx)
    for i in range(12):
        assert_almost_equal(back[i], a[i])


def test_one_matrix_multiplied_through_both_layers_agrees() raises:
    # MAX's matmul takes a TileTensor of raw dtype; numax's takes an Array
    # of a FloatLike. The same matrix reaches both through this seam, and
    # the answers have to be the same one.
    var ctx = DeviceContext.cpu()
    var a = _matrix()
    var b = _matrix()
    var through_max = zeros[dtype, 2, 2](ctx)
    max_matmul(through_max.tile(), a.tile(), b.tile(), ctx)
    ctx.synchronize()

    var through_numax = to_tensor[dtype, 2, 2](
        matmul[P, 2](to_array[P](a), to_array[P](b)), ctx
    )
    for i in range(4):
        assert_almost_equal(through_numax[i], through_max[i])


def _double[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return x + x


def test_a_max_kernels_output_view_feeds_a_numax_walk() raises:
    # `nn.reshape` hands back a view whose extents are run-time values and
    # whose strides are not the row-major pattern a static walk requires.
    # Nothing in numax could consume that before the strided walker; now it
    # goes straight in, and the result lands in an ordinary numax tensor.
    var ctx = DeviceContext.cpu()
    var a = zeros[dtype, 2, 3](ctx)
    for i in range(6):
        a[i] = Scalar[dtype](i)

    var reshaped = nn_reshape(a.tile(), Coord(3, 2))
    assert_equal(type_of(reshaped).all_dims_known, False)

    var out = zeros_dyn[dtype, 2](3, 2, ctx=ctx)
    map_strided[step=_double](reshaped, out.tile())
    for i in range(6):
        assert_almost_equal(out[i], Scalar[dtype](2 * i))


def test_to_tensor_complex_interval_compensated() raises:
    var ctx = DeviceContext.cpu()

    var c = Array[Complex[Float64], 4](fill=Complex[Float64](0.0, 0.0))
    for i in range(4):
        c[i] = Complex[Float64](Float64(i), Float64(-2 * i))
    var c_pair = to_tensor[dtype, 2, 2](c, ctx)
    for i in range(4):
        assert_almost_equal(c_pair[0][i], Float64(i))
        assert_almost_equal(c_pair[1][i], Float64(-2 * i))

    var iv = Array[Interval[Float64], 3](fill=Interval[Float64](0.0, 0.0))
    iv[0] = Interval[Float64](-1.0, 1.0)
    iv[1] = Interval[Float64](2.0, 3.0)
    iv[2] = Interval[Float64](4.5, 5.5)
    var iv_pair = to_tensor[dtype, 3](iv, ctx)
    assert_almost_equal(iv_pair[0][0], -1.0)
    assert_almost_equal(iv_pair[1][0], 1.0)
    assert_almost_equal(iv_pair[0][2], 4.5)
    assert_almost_equal(iv_pair[1][2], 5.5)

    var dd = Array[Compensated[dtype, 1], 2](
        fill=Compensated[dtype, 1](0.0, 0.0)
    )
    dd[0] = Compensated[dtype, 1](1.0, 1e-17)
    dd[1] = Compensated[dtype, 1](-2.5, -3e-17)
    var dd_pair = to_tensor[dtype, 2](dd, ctx)
    assert_almost_equal(dd_pair[0][0], 1.0)
    assert_almost_equal(dd_pair[1][0], 1e-17)
    assert_almost_equal(dd_pair[0][1], -2.5)
    assert_almost_equal(dd_pair[1][1], -3e-17)


def test_asarray_span_array_and_2d_rows() raises:
    var backing: List[Float64] = [1.5, -2.5, 3.5]
    var from_span = asarray(Span(backing))
    assert_equal(from_span.size(), 3)
    assert_almost_equal(from_span[0], 1.5)
    assert_almost_equal(from_span[2], 3.5)

    var arr = Array[Float64, 3](fill=0.0)
    arr[0] = 10.0
    arr[1] = 20.0
    arr[2] = 30.0
    var from_arr = asarray(arr)
    assert_equal(from_arr.size(), 3)
    assert_almost_equal(from_arr[1], 20.0)

    var rows = List[List[Float64]]()
    rows.append([1.0, 2.0, 3.0])
    rows.append([4.0, 5.0, 6.0])
    var mat = asarray(rows)
    assert_equal(mat.dim_at(0), 2)
    assert_equal(mat.dim_at(1), 3)
    assert_almost_equal(mat[0], 1.0)
    assert_almost_equal(mat[5], 6.0)

    var ragged = List[List[Float64]]()
    ragged.append([1.0, 2.0])
    ragged.append([3.0])
    var raised = False
    try:
        _ = asarray(ragged)
    except:
        raised = True
    assert_true(raised)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
