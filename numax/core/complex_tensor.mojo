"""First-class split-real/imaginary (`SoA`) complex tensors on CPU and GPU.

`ComplexTensor[dtype, LayoutType]` stores its real and imaginary parts as two
contiguous `Tensor[dtype, LayoutType]` buffers (`re` and `im`). Split SoA
storage vectorizes natively across SIMD lanes and GPU memory transactions,
avoids interleaved complex padding, delegates every elementwise operation and
complex matrix product directly to MAX's `elementwise` and `linalg.matmul`
engines, and converts zero-copy to and from `numax.fft.Spectrum`.
"""

from layout import Coord, TileTensor
from layout.layout import TensorLayout, row_major
from max.gpu.host import DeviceContext
from std.math import sqrt as _sqrt

from ._drive import _max_matmul
from .elementwise import (
    arctan2 as _atan2,
    cos as _cos,
    hypot as _hypot,
    sin as _sin,
)
from .ops import (
    add as _add,
    divide as _divide,
    multiply as _multiply,
    negative as _negative,
    subtract as _subtract,
)
from .tensor import (
    Dynamic,
    Static,
    Tensor,
    _HAS_AUTO_GPU,
    _LayoutOf,
    _context,
    _dyn_shape,
    ones,
    zeros,
    zeros_dyn,
)
from .tensorlike import dim, is_row_major


struct ComplexTensor[dtype_: DType, LayoutType_: TensorLayout](
    Movable, Writable where dtype_.is_floating_point()
):
    """A complex-valued tensor stored in Structure-of-Arrays `(re, im)` form.

    Parameters:
        dtype_: The floating-point precision of each component (`float32` or
            `float64`).
        LayoutType_: The layout shared by both `re` and `im`.
    """

    comptime dtype: DType = Self.dtype_
    comptime LayoutType: TensorLayout = Self.LayoutType_
    comptime rank: Int = Self.LayoutType_.rank

    var re: Tensor[Self.dtype, Self.LayoutType]
    """The real component tensor."""

    var im: Tensor[Self.dtype, Self.LayoutType]
    """The imaginary component tensor."""

    def __init__(
        out self,
        var re: Tensor[Self.dtype, Self.LayoutType],
        var im: Tensor[Self.dtype, Self.LayoutType],
    ):
        """Construct a `ComplexTensor` from owned `re` and `im` tensors."""
        self.re = re^
        self.im = im^

    def __init__(
        out self,
        var re_values: List[Scalar[Self.dtype]],
        var im_values: List[Scalar[Self.dtype]],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises where Self.LayoutType.all_dims_known:
        """Construct a statically shaped `ComplexTensor` from host lists."""
        var device = _context(ctx)
        self.re = Tensor[Self.dtype, Self.LayoutType](re_values^, device)
        self.im = Tensor[Self.dtype, Self.LayoutType](im_values^, device)

    def size(self) -> Int:
        """Total number of complex elements."""
        return self.re.size()

    def dim_at(self, axis: Int) raises -> Int:
        """Runtime extent along `axis`."""
        return self.re.dim_at(axis)

    def on_host(self) -> Bool:
        """Whether the buffers live in host-addressable memory."""
        return self.re.on_host()

    def context(self) raises -> DeviceContext.Unknown:
        """The `DeviceContext` owning both component buffers."""
        return self.re.context()

    def copy(self) raises -> Self:
        """Deep copy on `self`'s own device."""
        return Self(self.re.copy(), self.im.copy())

    def to(self, ctx: DeviceContext) raises -> Self:
        """Transfer both components to `ctx`."""
        return Self(self.re.to(ctx), self.im.to(ctx))

    def cpu(self) raises -> Self:
        """Return a host-resident copy."""
        return Self(self.re.cpu(), self.im.cpu())

    def gpu(self, ctx: DeviceContext) raises -> Self:
        """Return a copy resident on accelerator `ctx`."""
        return Self(self.re.gpu(ctx), self.im.gpu(ctx))

    def to_host(
        self,
    ) raises -> Tuple[List[Scalar[Self.dtype]], List[Scalar[Self.dtype]]]:
        """Copy real and imaginary parts to host `List`s."""
        return (self.re.to_host(), self.im.to_host())

    def unpack(
        deinit self,
    ) -> Tuple[
        Tensor[Self.dtype, Self.LayoutType],
        Tensor[Self.dtype, Self.LayoutType],
    ]:
        """Consume `self` into a `(re, im)` tuple (compatible with `Spectrum`).
        """
        return (self.re^, self.im^)

    def real(self) raises -> Tensor[Self.dtype, Self.LayoutType]:
        """Return an owned copy of the real part."""
        return self.re.copy()

    def imag(self) raises -> Tensor[Self.dtype, Self.LayoutType]:
        """Return an owned copy of the imaginary part."""
        return self.im.copy()

    def conj(
        self,
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        """Complex conjugate `(re, -im)` on `self`'s device."""
        return Self(self.re.copy(), _negative(self.im))

    def abs(
        self,
    ) raises -> Tensor[Self.dtype, Self.LayoutType] where (
        Self.dtype.is_floating_point()
        and is_row_major[Tensor[Self.dtype, Self.LayoutType]]
    ):
        """Elementwise modulus `hypot(re, im)` on `self`'s device."""
        return _hypot(self.re, self.im)

    def angle(
        self,
    ) raises -> Tensor[Self.dtype, Self.LayoutType] where (
        Self.dtype.is_floating_point()
        and is_row_major[Tensor[Self.dtype, Self.LayoutType]]
    ):
        """Elementwise phase angle `atan2(im, re)` in `(-pi, pi]`."""
        return _atan2(self.im, self.re)

    def norm(
        self,
    ) raises -> Scalar[Self.dtype] where (
        Self.dtype.is_floating_point()
        and is_row_major[Tensor[Self.dtype, Self.LayoutType]]
    ):
        """Frobenius / Euclidean 2-norm `sqrt(sum(|z|^2))`."""
        var r2 = self.re.norm()
        var i2 = self.im.norm()
        return _sqrt(r2 * r2 + i2 * i2)

    def T(
        self,
    ) raises -> StaticComplex[
        Self.dtype,
        dim[Tensor[Self.dtype, Self.LayoutType], 1],
        dim[Tensor[Self.dtype, Self.LayoutType], 0],
    ] where (Self.rank == 2 and Self.LayoutType.all_dims_known):
        """Transpose (without conjugation) of a static rank-2 complex matrix."""
        return StaticComplex[
            Self.dtype,
            dim[Tensor[Self.dtype, Self.LayoutType], 1],
            dim[Tensor[Self.dtype, Self.LayoutType], 0],
        ](self.re.T(), self.im.T())

    def T(
        self,
    ) raises -> DynamicComplex[Self.dtype, 2] where (
        Self.rank == 2 and not Self.LayoutType.all_dims_known
    ):
        """Transpose (without conjugation) of a dynamic rank-2 complex matrix.
        """
        return DynamicComplex[Self.dtype, 2](self.re.T(), self.im.T())

    def H(
        self,
    ) raises -> StaticComplex[
        Self.dtype,
        dim[Tensor[Self.dtype, Self.LayoutType], 1],
        dim[Tensor[Self.dtype, Self.LayoutType], 0],
    ] where (Self.rank == 2 and Self.LayoutType.all_dims_known):
        """Conjugate (Hermitian) transpose of a static rank-2 complex matrix."""
        return StaticComplex[
            Self.dtype,
            dim[Tensor[Self.dtype, Self.LayoutType], 1],
            dim[Tensor[Self.dtype, Self.LayoutType], 0],
        ](self.re.T(), _negative(self.im.T()))

    def H(
        self,
    ) raises -> DynamicComplex[Self.dtype, 2] where (
        Self.rank == 2 and not Self.LayoutType.all_dims_known
    ):
        """Conjugate (Hermitian) transpose of a dynamic rank-2 complex matrix.
        """
        return DynamicComplex[Self.dtype, 2](
            self.re.T(), _negative(self.im.T())
        )

    def __neg__(
        self,
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        return Self(_negative(self.re), _negative(self.im))

    def __add__(
        self, other: Self
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        return Self(_add(self.re, other.re), _add(self.im, other.im))

    def __sub__(
        self, other: Self
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        return Self(_subtract(self.re, other.re), _subtract(self.im, other.im))

    def __mul__(
        self, other: Self
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        # (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        var ac = _multiply(self.re, other.re)
        var bd = _multiply(self.im, other.im)
        var ad = _multiply(self.re, other.im)
        var bc = _multiply(self.im, other.re)
        return Self(_subtract(ac, bd), _add(ad, bc))

    def __mul__(
        self, scale: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        return Self(_multiply(self.re, scale), _multiply(self.im, scale))

    def __truediv__(
        self, other: Self
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        # (a + bi) / (c + di) = ((ac + bd) + (bc - ad)i) / (c^2 + d^2)
        var denom = _add(
            _multiply(other.re, other.re), _multiply(other.im, other.im)
        )
        var num_re = _add(
            _multiply(self.re, other.re), _multiply(self.im, other.im)
        )
        var num_im = _subtract(
            _multiply(self.im, other.re), _multiply(self.re, other.im)
        )
        return Self(_divide(num_re, denom), _divide(num_im, denom))

    def __truediv__(
        self, scale: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Tensor[Self.dtype, Self.LayoutType]]:
        return Self(_divide(self.re, scale), _divide(self.im, scale))

    def __matmul__[
        OtherLayout: TensorLayout
    ](
        self, other: ComplexTensor[Self.dtype, OtherLayout]
    ) raises -> StaticComplex[
        Self.dtype,
        dim[Tensor[Self.dtype, Self.LayoutType], 0],
        dim[Tensor[Self.dtype, OtherLayout], 1],
    ] where (
        Self.rank == 2
        and Self.LayoutType.all_dims_known
        and OtherLayout.rank == 2
        and OtherLayout.all_dims_known
        and dim[Tensor[Self.dtype, OtherLayout], 0]
        == dim[Tensor[Self.dtype, Self.LayoutType], 1]
    ):
        """Complex matrix product `self @ other` via 4 MAX GEMMs on `self`'s
        device: `(Ar@Br - Ai@Bi) + i(Ar@Bi + Ai@Br)`."""
        var ar_br = self.re @ other.re
        var ai_bi = self.im @ other.im
        var ar_bi = self.re @ other.im
        var ai_br = self.im @ other.re
        return StaticComplex[
            Self.dtype,
            dim[Tensor[Self.dtype, Self.LayoutType], 0],
            dim[Tensor[Self.dtype, OtherLayout], 1],
        ](_subtract(ar_br, ai_bi), _add(ar_bi, ai_br))

    def __matmul__(
        self, other: DynamicComplex[Self.dtype, 2]
    ) raises -> DynamicComplex[Self.dtype, 2] where (
        Self.rank == 2 and not Self.LayoutType.all_dims_known
    ):
        """Dynamic-shape complex matrix product `self @ other`."""
        var m = self.dim_at(0)
        var k = self.dim_at(1)
        var n = other.dim_at(1)
        if other.dim_at(0) != k:
            raise Error(
                "ComplexTensor.__matmul__: shape mismatch (",
                m,
                "x",
                k,
                " vs ",
                other.dim_at(0),
                "x",
                n,
                ")",
            )
        var ctx = self.context()
        var ar_br = zeros_dyn[Self.dtype, 2](m, n, ctx=ctx)
        var ai_bi = zeros_dyn[Self.dtype, 2](m, n, ctx=ctx)
        var ar_bi = zeros_dyn[Self.dtype, 2](m, n, ctx=ctx)
        var ai_br = zeros_dyn[Self.dtype, 2](m, n, ctx=ctx)
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.on_host() and not other.on_host():
                _max_matmul[target="gpu"](
                    ar_br.tile(), self.re.tile(), other.re.tile(), ctx
                )
                _max_matmul[target="gpu"](
                    ai_bi.tile(), self.im.tile(), other.im.tile(), ctx
                )
                _max_matmul[target="gpu"](
                    ar_bi.tile(), self.re.tile(), other.im.tile(), ctx
                )
                _max_matmul[target="gpu"](
                    ai_br.tile(), self.im.tile(), other.re.tile(), ctx
                )
                ctx.synchronize()
                return DynamicComplex[Self.dtype, 2](
                    _subtract(ar_br, ai_bi), _add(ar_bi, ai_br)
                )
        _max_matmul[target="cpu"](
            ar_br.tile(), self.re.tile(), other.re.tile(), ctx
        )
        _max_matmul[target="cpu"](
            ai_bi.tile(), self.im.tile(), other.im.tile(), ctx
        )
        _max_matmul[target="cpu"](
            ar_bi.tile(), self.re.tile(), other.im.tile(), ctx
        )
        _max_matmul[target="cpu"](
            ai_br.tile(), self.im.tile(), other.re.tile(), ctx
        )
        ctx.synchronize()
        return DynamicComplex[Self.dtype, 2](
            _subtract(ar_br, ai_bi), _add(ar_bi, ai_br)
        )

    def write_to[W: Writer](self, mut writer: W):
        """Format as `ComplexTensor(rank=..., size=..., dtype=...)`."""
        writer.write(
            "ComplexTensor(rank=",
            Self.rank,
            ", size=",
            self.size(),
            ", dtype=",
            Self.dtype,
            ")",
        )


comptime StaticComplex[dtype: DType, *dims: Int] = ComplexTensor[
    dtype, _LayoutOf[*dims]
]
"""A `ComplexTensor` with compile-time static extents."""

comptime DynamicComplex[dtype: DType, rank: Int] = ComplexTensor[
    dtype, Dynamic[dtype, rank].LayoutType
]
"""A `ComplexTensor` with run-time dynamic extents of compile-time `rank`."""


def complex_zeros[
    dtype: DType, *dims: Int
](
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> StaticComplex[dtype, *dims] where dtype.is_floating_point():
    """Return a zero-initialized `StaticComplex[dtype, *dims]` on `ctx`."""
    var device = _context(ctx)
    return StaticComplex[dtype, *dims](
        zeros[dtype, *dims](device), zeros[dtype, *dims](device)
    )


def complex_ones[
    dtype: DType, *dims: Int
](
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> StaticComplex[dtype, *dims] where dtype.is_floating_point():
    """Return a `1 + 0j` initialized `StaticComplex[dtype, *dims]` on `ctx`."""
    var device = _context(ctx)
    return StaticComplex[dtype, *dims](
        ones[dtype, *dims](device), zeros[dtype, *dims](device)
    )


def complex_zeros_dyn[
    dtype: DType, rank: Int
](
    *extents: Int,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> DynamicComplex[dtype, rank] where dtype.is_floating_point():
    """Return a zero-initialized `DynamicComplex[dtype, rank]` on `ctx`."""
    var device = _context(ctx)
    return DynamicComplex[dtype, rank](
        zeros_dyn[dtype, rank](*extents, ctx=device),
        zeros_dyn[dtype, rank](*extents, ctx=device),
    )


def complex_from_polar[
    dtype: DType, L: TensorLayout
](mag: Tensor[dtype, L], phase: Tensor[dtype, L]) raises -> ComplexTensor[
    dtype, L
] where (dtype.is_floating_point() and is_row_major[Tensor[dtype, L]]):
    """Build `mag * exp(i * phase) = mag * cos(phase) + i * mag * sin(phase)`
    on `mag`'s device."""
    return ComplexTensor[dtype, L](
        _multiply(mag, _cos(phase)), _multiply(mag, _sin(phase))
    )


def vdot[
    dtype: DType, L: TensorLayout
](a: ComplexTensor[dtype, L], b: ComplexTensor[dtype, L]) raises -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where (dtype.is_floating_point() and is_row_major[Tensor[dtype, L]]):
    """Hermitian inner product `sum(conj(a) * b)` returning `(re, im)`.
    `numpy.vdot` on complex tensors, running automatically on `a`'s device."""
    # conj(a_re + i a_im) * (b_re + i b_im)
    #   = (a_re*b_re + a_im*b_im) + i*(a_re*b_im - a_im*b_re)
    var re_part = _add(_multiply(a.re, b.re), _multiply(a.im, b.im)).sum()
    var im_part = _subtract(_multiply(a.re, b.im), _multiply(a.im, b.re)).sum()
    return (re_part, im_part)
