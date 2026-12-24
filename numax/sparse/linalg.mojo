"""Sparse linear-system and spectral solvers (`numax.sparse.linalg`).

Implements the core `scipy.sparse.linalg` suite in MAX's `TileTensor` /
`DeviceContext` idiom (`Extend` under `docs/parity.md`):

- `LinearOperator` trait and `JacobiPreconditioner`
- Device-resident Krylov solvers (CPU + GPU): `cg`, `minres`, `bicgstab`,
  `gmres`, and `lsqr` — vector updates and `spmv` stay on the operand's
  device so only scalar dot-products cross to host.
- Sparse spectral solvers: `eigsh` (Lanczos with full reorthogonalization),
  `eigs` (restarted Arnoldi), and `svds` (Golub-Kahan-Lanczos bidiagonalization).
- Direct sparse solver: `splu` / `SparseLU` (Reverse Cuthill-McKee ordering +
  sparse LU with partial pivoting) and `spsolve`.
"""

from numax.core._repr import write_struct
from std.math import abs as _abs
from std.math import hypot as _hypot
from std.math import sqrt as _sqrt

from layout import Coord, row_major
from max.gpu.host import DeviceContext
from std.sys.info import simd_width_of, size_of

from numax.core._drive import (
    _can_auto_gpu,
    _flat,
    _FlatIn,
    _FlatOut,
    _launch,
    _MutOf,
    _parallel,
    _tasks,
)
from numax.core.rowwise import RowCoord, reduce_all
from numax.core.tensor import Dynamic, _dyn_shape
from numax.core.tensorlike import TensorLike, is_row_major
from numax.linalg.common import _mut_view_as
from numax.linalg.eigen import eigh as _dense_eigh
from numax.linalg.eigen import eigvals as _dense_eigvals
from numax.linalg.eigen import svd as _dense_svd
from numax.sparse.formats import CSRMatrix
from numax.sparse.ops import spmv, spmv_into


# ===========================================================================
# LinearOperator trait & result structs
# ===========================================================================


trait LinearOperator:
    """Matrix-free linear operator interface for Krylov and spectral solvers."""

    comptime dtype: DType

    def nrows(self) -> Int:
        ...

    def ncols(self) -> Int:
        ...

    def matvec(
        self, x: Dynamic[Self.dtype, 1]
    ) raises -> Dynamic[Self.dtype, 1]:
        ...


struct SparseSolveResult[dtype: DType](Movable, Writable):
    """Solution returned by iterative sparse solvers (`cg`, `minres`,
    `bicgstab`, `gmres`, `lsqr`)."""

    var x: Dynamic[Self.dtype, 1]
    var converged: Bool
    var iterations: Int
    var residual_norm: Float64

    def __init__(
        out self,
        var x: Dynamic[Self.dtype, 1],
        converged: Bool,
        iterations: Int,
        residual_norm: Float64,
    ):
        self.x = x^
        self.converged = converged
        self.iterations = iterations
        self.residual_norm = residual_norm

    def _to(var self, ctx: DeviceContext.Unknown) raises -> Self:
        """The same result with its tensors on `ctx`."""
        return Self(
            self.x.to(ctx), self.converged, self.iterations, self.residual_norm
        )

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseEighResult[dtype: DType](Movable, Writable):
    """Top/bottom `k` symmetric eigenpairs returned by `eigsh`."""

    var eigenvalues: Dynamic[Self.dtype, 1]
    var eigenvectors: Dynamic[Self.dtype, 2]
    var converged: Bool

    def __init__(
        out self,
        var eigenvalues: Dynamic[Self.dtype, 1],
        var eigenvectors: Dynamic[Self.dtype, 2],
        converged: Bool,
    ):
        self.eigenvalues = eigenvalues^
        self.eigenvectors = eigenvectors^
        self.converged = converged

    def _to(var self, ctx: DeviceContext.Unknown) raises -> Self:
        """The same result with its tensors on `ctx`."""
        return Self(
            self.eigenvalues.to(ctx), self.eigenvectors.to(ctx), self.converged
        )

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseEigResult[dtype: DType](Movable, Writable):
    """Top `k` eigenvalues (real and imaginary parts) returned by `eigs`."""

    var real: Dynamic[Self.dtype, 1]
    var imag: Dynamic[Self.dtype, 1]
    var converged: Bool

    def __init__(
        out self,
        var real: Dynamic[Self.dtype, 1],
        var imag: Dynamic[Self.dtype, 1],
        converged: Bool,
    ):
        self.real = real^
        self.imag = imag^
        self.converged = converged

    def _to(var self, ctx: DeviceContext.Unknown) raises -> Self:
        """The same result with its tensors on `ctx`."""
        return Self(self.real.to(ctx), self.imag.to(ctx), self.converged)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseSVDResult[dtype: DType](Movable, Writable):
    """Top `k` singular triplets `(u, s, vt)` returned by `svds`."""

    var u: Dynamic[Self.dtype, 2]
    var s: Dynamic[Self.dtype, 1]
    var vt: Dynamic[Self.dtype, 2]

    def __init__(
        out self,
        var u: Dynamic[Self.dtype, 2],
        var s: Dynamic[Self.dtype, 1],
        var vt: Dynamic[Self.dtype, 2],
    ):
        self.u = u^
        self.s = s^
        self.vt = vt^

    def _to(var self, ctx: DeviceContext.Unknown) raises -> Self:
        """The same result with its tensors on `ctx`."""
        return Self(self.u.to(ctx), self.s.to(ctx), self.vt.to(ctx))

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


# ===========================================================================
# Device-resident vector helpers (work identically on CPU and GPU)
# ===========================================================================


def _zeros_1d[
    dtype: DType
](n: Int, ctx: DeviceContext.Unknown) raises -> Dynamic[dtype, 1]:
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), ctx)


def _to_dyn1d[
    dtype: DType, B: TensorLike
](b: B, ctx: DeviceContext.Unknown) raises -> Dynamic[dtype, 1]:
    return Dynamic[dtype, 1](
        row_major(_dyn_shape[1](b.size())), b.to_host[dtype](), ctx
    )


def _needs_host[dtype: DType](a: CSRMatrix[dtype]) -> Bool:
    """Whether `a` is on a device this build launches no `dtype` kernel for,
    in which case a solver works on a host copy and moves its answer back."""
    comptime if _can_auto_gpu[dtype]():
        return False
    else:
        return a.is_on_device()


def _work[dtype: DType](n: Int, terms: Int) -> Int:
    """`n * terms` vectorized multiply-adds in the scalar ones `_tasks`
    counts. A quarter of the lane count, since a long vector is bound by
    memory before it is bound by arithmetic."""
    return n * terms * 4 // simd_width_of[dtype]()


def _span(n: Int, tasks: Int, task: Int, lanes: Int) -> Int:
    """Where `task` starts when `n` elements are cut on `lanes` boundaries."""
    return n if task == tasks else n * task // tasks // lanes * lanes


def _run[
    Body: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    //,
    dtype: DType,
](
    body: Body,
    n: Int,
    ctx: DeviceContext.Unknown,
    on_host: Bool,
    terms: Int = 1,
) raises:
    """`body` over `n` elements where the vectors live, queued on a device.

    On the host the cut is `_span`'s, the one `_Sums` uses, rather than
    `elementwise`'s: an update and an inner product that split a vector
    differently pass its cache lines between cores on every iteration, which
    measured 570 us for a pair over a million `float32` against 90 us when
    they agree. `terms` is the multiply-adds per element.
    """
    comptime if _can_auto_gpu[dtype]():
        if not on_host:
            _launch[gpu=True, lanes=1](body, n, ctx)
            return
    comptime lanes = simd_width_of[dtype]()
    var tasks = _tasks(n, _work[dtype](n, terms))

    def run(task: Int) {imm body, var n, var tasks}:
        var i = _span(n, tasks, task, lanes)
        var end = _span(n, tasks, task + 1, lanes)
        while i + lanes <= end:
            body[lanes](Coord(i))
            i += lanes
        while i < end:
            body[1](Coord(i))
            i += 1

    _parallel(run, tasks, _work[dtype](n, terms))


def _writable[
    T: TensorLike, origin: ImmOrigin, //, *, dtype: DType = T.dtype
](ref[origin] a: T) raises -> _FlatOut[
    dtype, _MutOf[origin]
] where is_row_major[T]:
    """`a` as a destination that may also be one of the operands. Every
    kernel here reads element `i` before it writes element `i`."""
    return _FlatOut[dtype, _MutOf[origin]](
        ptr=_mut_view_as[dtype](a).unsafe_ptr(),
        layout=row_major(Coord(a.size())),
    )


def _scale_into[
    dtype: DType
](dst: Dynamic[dtype, 1], c: Float64, v: Dynamic[dtype, 1]) raises:
    """`dst = c v`, in place when they are the same vector."""
    var out = _writable(dst)
    var vs = _flat(v)
    var cs = Scalar[dtype](c)

    @always_inline
    def body[w: Int, alignment: Int = 1](i: Coord) {var out, var vs, var cs}:
        out.store[w](i, cs * vs.load[w](i))

    _run[dtype](body, dst.size(), dst.context(), dst.on_host())


def _add_into[
    dtype: DType
](
    dst: Dynamic[dtype, 1],
    a: Float64,
    u: Dynamic[dtype, 1],
    b: Float64,
    v: Dynamic[dtype, 1],
) raises:
    """`dst = a u + b v`; `dst` may be either operand."""
    var out = _writable(dst)
    var us = _flat(u)
    var vs = _flat(v)
    var ca = Scalar[dtype](a)
    var cb = Scalar[dtype](b)

    @always_inline
    def body[
        w: Int, alignment: Int = 1
    ](i: Coord) {var out, var us, var vs, var ca, var cb}:
        out.store[w](i, ca * us.load[w](i) + cb * vs.load[w](i))

    _run[dtype](body, dst.size(), dst.context(), dst.on_host())


def _add_into[
    dtype: DType
](
    dst: Dynamic[dtype, 1],
    a: Float64,
    u: Dynamic[dtype, 1],
    b: Float64,
    v: Dynamic[dtype, 1],
    c: Float64,
    t: Dynamic[dtype, 1],
) raises:
    """`dst = a u + b v + c t`; `dst` may be any operand."""
    var out = _writable(dst)
    var us = _flat(u)
    var vs = _flat(v)
    var ts = _flat(t)
    var ca = Scalar[dtype](a)
    var cb = Scalar[dtype](b)
    var cc = Scalar[dtype](c)

    @always_inline
    def body[
        w: Int, alignment: Int = 1
    ](i: Coord) {var out, var us, var vs, var ts, var ca, var cb, var cc}:
        out.store[w](
            i,
            ca * us.load[w](i) + cb * vs.load[w](i) + cc * ts.load[w](i),
        )

    _run[dtype](body, dst.size(), dst.context(), dst.on_host())


def _precondition[
    dtype: DType
](
    dst: Dynamic[dtype, 1],
    inv_d: Dynamic[dtype, 1],
    v: Dynamic[dtype, 1],
    jacobi: Bool,
) raises:
    """`dst = D^-1 v`, or a copy of `v` without a preconditioner."""
    if not jacobi:
        _scale_into(dst, 1.0, v)
        return
    var out = _writable(dst)
    var ds = _flat(inv_d)
    var vs = _flat(v)

    @always_inline
    def body[w: Int, alignment: Int = 1](i: Coord) {var out, var ds, var vs}:
        out.store[w](i, ds.load[w](i) * vs.load[w](i))

    _run[dtype](body, dst.size(), dst.context(), dst.on_host())


struct _Sums[dtype: DType](Movable):
    """Inner products queued on the vectors' device and read back together.

    A reduction costs a few microseconds to queue and a round trip to read,
    so an iteration that needs three of them should wait once.
    """

    var out: Dynamic[Self.dtype, 1]
    var used: Int

    def __init__(out self, capacity: Int, ctx: DeviceContext.Unknown) raises:
        self.out = _zeros_1d[Self.dtype](capacity, ctx)
        self.used = 0

    def add(
        mut self, a: Dynamic[Self.dtype, 1], b: Dynamic[Self.dtype, 1]
    ) raises:
        """Queue `a . b` into the next slot."""
        self._add_rows(_flat(a), 1, b)

    def add_rows(
        mut self,
        rows: Dynamic[Self.dtype, 2],
        count: Int,
        v: Dynamic[Self.dtype, 1],
    ) raises:
        """Queue `rows[j] . v` for the first `count` rows, a slot each."""
        self._add_rows(_flat(rows), count, v)

    def _add_rows[
        origin: ImmOrigin, //
    ](
        mut self,
        rows: _FlatIn[Self.dtype, origin],
        count: Int,
        v: Dynamic[Self.dtype, 1],
    ) raises:
        var n = v.size()
        var vs = _flat(v)
        var first = self.used
        self.used += count

        comptime if _can_auto_gpu[Self.dtype]():
            if not self.out.on_host():

                @always_inline
                def times[
                    w: Int
                ](tile: SIMD[Self.dtype, w], idx: RowCoord[1]) {var vs} -> SIMD[
                    Self.dtype, w
                ]:
                    return tile * vs.load[w](idx)

                for j in range(count):
                    reduce_all[monoid="sum", gpu=True](
                        _FlatIn[Self.dtype, origin](
                            ptr=rows.unsafe_ptr().unsafe_offset(j * n),
                            layout=row_major(Coord(n)),
                        ),
                        _FlatOut[Self.dtype, _MutOf[origin_of(self.out)]](
                            ptr=_writable(self.out)
                            .unsafe_ptr()
                            .unsafe_offset(first + j),
                            layout=row_major(Coord(1)),
                        ),
                        times,
                        n,
                        Optional(self.out.context()),
                    )
                return

        comptime lanes = simd_width_of[Self.dtype]()
        var tasks = _tasks(n, _work[Self.dtype](n, count))
        # A cache line or more per task, so no two write to the same one.
        var stride = count + 128 // size_of[Self.dtype]()
        var partial = List[Scalar[Self.dtype]](length=tasks * stride, fill=0)
        var parts = Span(partial)

        def run(
            task: Int,
        ) {
            var rows, var vs, mut parts, var n, var tasks, var count, var stride
        }:
            var start = _span(n, tasks, task, lanes)
            var end = _span(n, tasks, task + 1, lanes)
            for j in range(count):
                var acc = Array[SIMD[Self.dtype, lanes], 4](fill=0)
                var i = start
                while i + 4 * lanes <= end:
                    comptime for u in range(4):
                        acc[u] += rows.load[lanes](
                            Coord(j * n + i + u * lanes)
                        ) * vs.load[lanes](Coord(i + u * lanes))
                    i += 4 * lanes
                var total = (acc[0] + acc[1] + acc[2] + acc[3]).reduce_add()
                while i < end:
                    total += rows[Coord(j * n + i)] * vs[Coord(i)]
                    i += 1
                parts[task * stride + j] = total

        _parallel(run, tasks, _work[Self.dtype](n, count))
        for j in range(count):
            var total = Scalar[Self.dtype](0)
            for task in range(tasks):
                total += partial[task * stride + j]
            self.out[first + j] = total

    def read(mut self) raises -> List[Float64]:
        """The queued products in order, after one wait."""
        var values = self.out.to_host[DType.float64]()
        values.shrink(self.used)
        self.used = 0
        return values^


def _dot_s[
    dtype: DType
](
    mut sums: _Sums[dtype], a: Dynamic[dtype, 1], b: Dynamic[dtype, 1]
) raises -> Float64:
    sums.add(a, b)
    return sums.read()[0]


def _nrm2_s[
    dtype: DType
](mut sums: _Sums[dtype], a: Dynamic[dtype, 1]) raises -> Float64:
    return _sqrt(max(_dot_s(sums, a, a), 0.0))


struct _Basis[dtype: DType](Movable):
    """Orthonormal Krylov vectors, one per row of a single allocation."""

    var vectors: Dynamic[Self.dtype, 2]
    var coef: _Sums[Self.dtype]
    var count: Int
    var n: Int

    def __init__(
        out self, capacity: Int, n: Int, ctx: DeviceContext.Unknown
    ) raises:
        self.vectors = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](capacity, n)), ctx
        )
        # Two passes of projections and a norm.
        self.coef = _Sums[Self.dtype](2 * capacity + 1, ctx)
        self.count = 0
        self.n = n

    def append(mut self, v: Dynamic[Self.dtype, 1], scale: Float64) raises:
        """Add `scale v`."""
        var out = _writable(self.vectors)
        var vs = _flat(v)
        var cs = Scalar[Self.dtype](scale)
        var base = self.count * self.n

        @always_inline
        def body[
            w: Int, alignment: Int = 1
        ](i: Coord) {var out, var vs, var cs, var base}:
            out.store[w](Coord(base + Int(i[0].value())), cs * vs.load[w](i))

        _run[Self.dtype](body, self.n, v.context(), v.on_host())
        self.count += 1

    def _subtract(self, w: Dynamic[Self.dtype, 1], first: Int) raises:
        """`w -= V^T c` for the `count` coefficients from slot `first`."""
        var out = _writable(w)
        var vs = _flat(self.vectors)
        var cs = _flat(self.coef.out)
        var n = self.n
        var count = self.count

        @always_inline
        def body[
            width: Int, alignment: Int = 1
        ](i: Coord) {var out, var vs, var cs, var n, var count, var first}:
            var at = Int(i[0].value())
            var acc = out.load[width](i)
            for j in range(count):
                acc -= cs[Coord(first + j)] * vs.load[width](Coord(j * n + at))
            out.store[width](i, acc)

        _run[Self.dtype](body, n, w.context(), w.on_host(), count)

    def orthogonalize(
        mut self, w: Dynamic[Self.dtype, 1]
    ) raises -> List[Float64]:
        """Remove from `w` its part along every vector here, in place.

        Classical Gram-Schmidt, twice, which is as orthogonal as the
        modified form and lets all the projections of a pass be queued
        together: one wait in total rather than one per vector.

        Returns:
            The `count` projections, then the norm of what is left.
        """
        for _ in range(2):
            var first = self.coef.used
            self.coef.add_rows(self.vectors, self.count, w)
            self._subtract(w, first)
        self.coef.add(w, w)
        var raw = self.coef.read()
        var h = List[Float64](capacity=self.count + 1)
        for j in range(self.count):
            h.append(raw[j] + raw[self.count + j])
        h.append(_sqrt(max(raw[2 * self.count], 0.0)))
        return h^

    def combine(
        self, weights: List[Float64], k: Int, by_row: Bool = False
    ) raises -> Dynamic[Self.dtype, 2]:
        """`V^T S` as `n x k`, or its transpose `k x n` when `by_row`.

        `weights` is `S`, row-major, with a row per vector in the basis and
        `k` columns.
        """
        var ctx = self.vectors.context()
        var ws = _to_dyn1d_list[Self.dtype](weights, ctx)
        var n = self.n
        var count = self.count
        var out = Dynamic[Self.dtype, 2]._uninitialized(
            ctx,
            row_major(_dyn_shape[2](k, n) if by_row else _dyn_shape[2](n, k)),
        )
        var dst = _writable(out)
        var vs = _flat(self.vectors)
        var cs = _flat(ws)

        @always_inline
        def body[
            w: Int, alignment: Int = 1
        ](i: Coord) {
            var dst, var vs, var cs, var n, var count, var k, var by_row
        }:
            # One element at a time: a lane of outputs is not a lane of `V`.
            comptime for lane in range(w):
                var at = Int(i[0].value()) + lane
                var elem = at % n if by_row else at // k
                var col = at // n if by_row else at % k
                var acc = Scalar[Self.dtype](0)
                for j in range(count):
                    acc += cs[Coord(j * k + col)] * vs[Coord(j * n + elem)]
                dst.store[1](Coord(at), acc)

        _run[Self.dtype](body, n * k, ctx, self.vectors.on_host(), count)
        return out^


def _to_dyn1d_list[
    dtype: DType
](values: List[Float64], ctx: DeviceContext.Unknown) raises -> Dynamic[
    dtype, 1
]:
    var out = List[Scalar[dtype]](capacity=len(values))
    for i in range(len(values)):
        out.append(Scalar[dtype](values[i]))
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](len(values))), out^, ctx)


def _start_vector[
    dtype: DType
](
    n: Int,
    step: Int,
    shift: Int,
    modulus: Int,
    offset: Float64,
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """A fixed, non-symmetric unit vector to start a Lanczos or Arnoldi run
    from. Fixed, so a run repeats; non-symmetric, so it is not orthogonal to
    a mode of a symmetric problem."""
    var values = List[Float64](capacity=n)
    var total = 0.0
    for i in range(n):
        var v = Float64((i * step + shift) % modulus - modulus // 2) + offset
        values.append(v)
        total += v * v
    var scale = 1.0 / _sqrt(total)
    for i in range(n):
        values[i] *= scale
    return _to_dyn1d_list[dtype](values, ctx)


def _jacobi_inv_diag[
    dtype: DType
](a: CSRMatrix[dtype], jacobi: Bool) raises -> Dynamic[dtype, 1]:
    """`1 / diag(A)` for `_precondition`, or a placeholder it never reads."""
    if not jacobi:
        return _zeros_1d[dtype](1, a.context())
    var diag = a.diagonal()
    var ctx = a.context()
    var h = diag.to_host()
    var inv = List[Scalar[dtype]](length=len(h), fill=Scalar[dtype](1))
    for i in range(len(h)):
        if _abs(Float64(h[i])) > 1e-30:
            inv[i] = Scalar[dtype](1.0 / Float64(h[i]))
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](len(h))), inv^, ctx)


# ===========================================================================
# 1. Conjugate Gradient (cg) — SPD systems (CPU + GPU)
# ===========================================================================


def cg[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve symmetric positive-definite `A x = b` via (preconditioned) CG.

    Runs natively on `a`'s device (CPU or GPU): SpMV and vector arithmetic
    stay on device, transferring only scalar inner products per iteration.
    """
    if a.nrows != a.ncols:
        raise Error("cg: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("cg: RHS length mismatch")
    var ctx = a.context()
    if _needs_host(a):
        var cpu = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
        return cg(a.cpu(), _to_dyn1d[dtype](b, cpu), tol, maxiter, jacobi)._to(
            ctx
        )
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var sums = _Sums[dtype](2, ctx)
    var r = _to_dyn1d[dtype](b, ctx)
    var x = _zeros_1d[dtype](n, ctx)
    var b_norm = _nrm2_s(sums, r)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var inv_d = _jacobi_inv_diag[dtype](a, jacobi)
    var z = _zeros_1d[dtype](n if jacobi else 1, ctx)
    var p = _zeros_1d[dtype](n, ctx)
    var ap = _zeros_1d[dtype](n, ctx)
    _precondition(p, inv_d, r, jacobi)
    var rz_old = _dot_s(sums, r, p)
    var abs_tol = tol * b_norm

    var it = 0
    var res_norm = b_norm
    while it < limit and res_norm > abs_tol:
        it += 1
        spmv_into(a, p, ap)
        var pap = _dot_s(sums, p, ap)
        if _abs(pap) < 1e-30:
            break
        var alpha = rz_old / pap
        _add_into(x, 1.0, x, alpha, p)
        _add_into(r, 1.0, r, -alpha, ap)
        # One wait for the residual norm and the next direction's `r . z`.
        sums.add(r, r)
        if jacobi:
            _precondition(z, inv_d, r, True)
            sums.add(r, z)
        var both = sums.read()
        var rz_new = both[1] if jacobi else both[0]
        res_norm = _sqrt(max(both[0], 0.0))
        if res_norm <= abs_tol or _abs(rz_old) < 1e-30:
            break
        _add_into(p, 1.0, z if jacobi else r, rz_new / rz_old, p)
        rz_old = rz_new

    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 2. MINRES — Symmetric Indefinite systems (CPU + GPU)
# ===========================================================================


def minres[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve symmetric (possibly indefinite) `A x = b` via Paige-Saunders MINRES.
    """
    if a.nrows != a.ncols:
        raise Error("minres: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("minres: RHS length mismatch")
    var ctx = a.context()
    if _needs_host(a):
        var cpu = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
        return minres(a.cpu(), _to_dyn1d[dtype](b, cpu), tol, maxiter)._to(ctx)
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var sums = _Sums[dtype](1, ctx)
    var b_vec = _to_dyn1d[dtype](b, ctx)
    var beta1 = _nrm2_s(sums, b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if beta1 == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var abs_tol = tol * beta1
    var v_prev = _zeros_1d[dtype](n, ctx)
    var v = _zeros_1d[dtype](n, ctx)
    _scale_into(v, 1.0 / beta1, b_vec)
    var w_prev = _zeros_1d[dtype](n, ctx)
    var w = _zeros_1d[dtype](n, ctx)

    var cs_old = 1.0
    var sn_old = 0.0
    var cs = 1.0
    var sn = 0.0
    var phi_bar = beta1
    var beta_old = 0.0

    var av = _zeros_1d[dtype](n, ctx)
    var it = 0
    while it < limit and _abs(phi_bar) > abs_tol:
        it += 1
        spmv_into(a, v, av)
        var alpha = _dot_s(sums, v, av)
        # The next Lanczos vector, written over the one it retires.
        _add_into(v_prev, 1.0, av, -alpha, v, -beta_old, v_prev)
        var beta_new = _nrm2_s(sums, v_prev)

        # Apply Q_{k-2} and Q_{k-1} (each [[c, s], [-s, c]]) to column k of T_k
        var eps = sn_old * beta_old
        var delta_1 = cs_old * beta_old
        var delta = cs * delta_1 + sn * alpha
        var gamma_bar = -sn * delta_1 + cs * alpha

        var gamma = _hypot(gamma_bar, beta_new)
        if gamma < 1e-30:
            break
        var cs_new = gamma_bar / gamma
        var sn_new = beta_new / gamma

        var phi = cs_new * phi_bar
        phi_bar = -sn_new * phi_bar

        _add_into(
            w_prev, 1.0 / gamma, v, -delta / gamma, w, -eps / gamma, w_prev
        )
        _add_into(x, 1.0, x, phi, w_prev)
        swap(w, w_prev)
        if beta_new <= 1e-30:
            break
        _scale_into(v_prev, 1.0 / beta_new, v_prev)
        swap(v, v_prev)

        cs_old = cs
        sn_old = sn
        cs = cs_new
        sn = sn_new
        beta_old = beta_new

    spmv_into(a, x, av)
    _add_into(av, 1.0, b_vec, -1.0, av)
    var res_norm = _nrm2_s(sums, av)
    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 3. BiCGSTAB — General non-symmetric systems (CPU + GPU)
# ===========================================================================


def bicgstab[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve general non-symmetric `A x = b` via (preconditioned) BiCGSTAB."""
    if a.nrows != a.ncols:
        raise Error("bicgstab: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("bicgstab: RHS length mismatch")
    var ctx = a.context()
    if _needs_host(a):
        var cpu = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
        return bicgstab(
            a.cpu(), _to_dyn1d[dtype](b, cpu), tol, maxiter, jacobi
        )._to(ctx)
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var sums = _Sums[dtype](3, ctx)
    var r_hat = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(sums, r_hat)
    var x = _zeros_1d[dtype](n, ctx)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var abs_tol = tol * b_norm
    var inv_d = _jacobi_inv_diag[dtype](a, jacobi)
    var r = r_hat.copy()
    var rho = b_norm * b_norm
    var rho_old = 1.0
    var alpha = 1.0
    var omega = 1.0
    var v = _zeros_1d[dtype](n, ctx)
    var p = _zeros_1d[dtype](n, ctx)
    var t = _zeros_1d[dtype](n, ctx)
    var y = _zeros_1d[dtype](n, ctx)
    var z = _zeros_1d[dtype](n, ctx)

    var res_norm = b_norm
    var it = 0
    while it < limit and res_norm > abs_tol:
        it += 1
        if _abs(rho) < 1e-30:
            break
        var beta = (rho / rho_old) * (alpha / omega) if it > 1 else 0.0
        _add_into(p, 1.0, r, beta, p, -beta * omega, v)

        _precondition(y, inv_d, p, jacobi)
        spmv_into(a, y, v)
        var r_hat_v = _dot_s(sums, r_hat, v)
        if _abs(r_hat_v) < 1e-30:
            break
        alpha = rho / r_hat_v
        # `r` holds the half-step residual `s` from here to its update.
        _add_into(r, 1.0, r, -alpha, v)
        _precondition(z, inv_d, r, jacobi)
        spmv_into(a, z, t)
        sums.add(r, r)
        sums.add(t, t)
        sums.add(t, r)
        var half = sums.read()
        var s_norm = _sqrt(max(half[0], 0.0))
        if s_norm <= abs_tol or _abs(half[1]) < 1e-30:
            _add_into(x, 1.0, x, alpha, y)
            res_norm = s_norm
            break

        omega = half[2] / half[1]
        _add_into(x, 1.0, x, alpha, y, omega, z)
        _add_into(r, 1.0, r, -omega, t)
        sums.add(r, r)
        sums.add(r_hat, r)
        var full = sums.read()
        res_norm = _sqrt(max(full[0], 0.0))
        rho_old = rho
        rho = full[1]
        if _abs(omega) < 1e-30:
            break

    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 4. Restarted GMRES(m) — General non-symmetric systems (CPU + GPU)
# ===========================================================================


def gmres[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    restart: Int = 30,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve general non-symmetric `A x = b` via restarted Arnoldi GMRES(m)."""
    if a.nrows != a.ncols:
        raise Error("gmres: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("gmres: RHS length mismatch")
    var ctx = a.context()
    if _needs_host(a):
        var cpu = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
        return gmres(
            a.cpu(), _to_dyn1d[dtype](b, cpu), tol, restart, maxiter, jacobi
        )._to(ctx)
    var m = min(max(restart, 1), n)
    var max_restarts = maxiter if maxiter > 0 else max(10 * n // m + 1, 20)

    var sums = _Sums[dtype](1, ctx)
    var b_vec = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(sums, b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var inv_d = _jacobi_inv_diag[dtype](a, jacobi)
    var abs_tol = tol * b_norm
    var total_iters = 0
    var res_norm: Float64
    var basis = _Basis[dtype](m + 1, n, ctx)
    var w = _zeros_1d[dtype](n, ctx)
    var z = _zeros_1d[dtype](n, ctx)

    for _ in range(max_restarts):
        spmv_into(a, x, w)
        _add_into(w, 1.0, b_vec, -1.0, w)
        var beta = _nrm2_s(sums, w)
        res_norm = beta
        if res_norm <= abs_tol:
            break
        basis.count = 0
        basis.append(w, 1.0 / beta)

        # Small (m+1) x m upper Hessenberg matrix on host
        var h = List[Float64](length=(m + 1) * m, fill=0.0)
        var cs = List[Float64](length=m, fill=0.0)
        var sn = List[Float64](length=m, fill=0.0)
        var g = List[Float64](length=m + 1, fill=0.0)
        g[0] = beta
        # What the last step left in `w`, normalized: the newest vector.
        _scale_into(w, 1.0 / beta, w)

        var k_done = 0
        for j in range(m):
            total_iters += 1
            _precondition(z, inv_d, w, jacobi)
            spmv_into(a, z, w)
            var column = basis.orthogonalize(w)
            for i in range(j + 2):
                h[i * m + j] = column[i]
            var h_next = column[j + 1]
            var grow = 1.0 / h_next if h_next > 1e-30 else 0.0
            _scale_into(w, grow, w)
            basis.append(w, 1.0)

            # Apply prior Givens rotations to column j of H
            for i in range(j):
                var t1 = h[i * m + j]
                var t2 = h[(i + 1) * m + j]
                h[i * m + j] = cs[i] * t1 + sn[i] * t2
                h[(i + 1) * m + j] = -sn[i] * t1 + cs[i] * t2

            # Compute new Givens rotation j
            var a_jj = h[j * m + j]
            var b_jj = h[(j + 1) * m + j]
            var denom = _hypot(a_jj, b_jj)
            if denom < 1e-30:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = a_jj / denom
                sn[j] = b_jj / denom
            h[j * m + j] = cs[j] * a_jj + sn[j] * b_jj
            h[(j + 1) * m + j] = 0.0

            var gj = g[j]
            g[j] = cs[j] * gj
            g[j + 1] = -sn[j] * gj

            k_done = j + 1
            res_norm = _abs(g[j + 1])
            if res_norm <= abs_tol:
                break

        # Back-substitution for y in R y = g[0:k_done]
        var y = List[Float64](length=k_done, fill=0.0)
        for step in range(k_done):
            var i = k_done - 1 - step
            var s = g[i]
            for j in range(i + 1, k_done):
                s -= h[i * m + j] * y[j]
            var diag_val = h[i * m + i]
            y[i] = s / diag_val if _abs(diag_val) > 1e-30 else 0.0

        # `x += D^-1 V^T y`, through `z` and `w`.
        basis.count = k_done
        var dx = basis.combine(y, 1).flatten()
        _precondition(z, inv_d, dx, jacobi)
        _add_into(x, 1.0, x, 1.0, z)
        if res_norm <= abs_tol:
            break

    spmv_into(a, x, w)
    _add_into(w, 1.0, b_vec, -1.0, w)
    res_norm = _nrm2_s(sums, w)
    return SparseSolveResult[dtype](
        x^, res_norm <= abs_tol, total_iters, res_norm
    )


# ===========================================================================
# 5. LSQR — Sparse Least Squares (Golub-Kahan Bidiagonalization, CPU + GPU)
# ===========================================================================


def lsqr[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    damp: Float64 = 0.0,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve sparse least-squares `min ||A x - b||_2^2 + damp^2 ||x||_2^2`."""
    var m = a.nrows
    var n = a.ncols
    if b.size() != m:
        raise Error("lsqr: RHS length mismatch")
    var ctx = a.context()
    if _needs_host(a):
        var cpu = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
        return lsqr(a.cpu(), _to_dyn1d[dtype](b, cpu), tol, maxiter, damp)._to(
            ctx
        )
    var limit = maxiter if maxiter > 0 else max(4 * max(m, n), 100)

    var at = a.transpose()
    var sums = _Sums[dtype](1, ctx)
    var u = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(sums, u)
    var beta = b_norm
    var x = _zeros_1d[dtype](n, ctx)
    if beta == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    _scale_into(u, 1.0 / beta, u)
    var v = spmv(at, u)
    var alpha = _nrm2_s(sums, v)
    if alpha == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, beta)
    _scale_into(v, 1.0 / alpha, v)

    var w = v.copy()
    var av = _zeros_1d[dtype](m, ctx)
    var atu = _zeros_1d[dtype](n, ctx)
    var phi_bar = beta
    var rho_bar = alpha
    var anorm = 0.0
    var res_norm = beta
    var it = 0

    while it < limit:
        it += 1
        spmv_into(a, v, av)
        _add_into(u, 1.0, av, -alpha, u)
        beta = _nrm2_s(sums, u)
        _scale_into(u, 1.0 / beta if beta > 0.0 else 0.0, u)

        spmv_into(at, u, atu)
        _add_into(v, 1.0, atu, -beta, v)
        alpha = _nrm2_s(sums, v)
        _scale_into(v, 1.0 / alpha if alpha > 0.0 else 0.0, v)

        # Plane rotation for damping
        var rho_bar1 = _hypot(rho_bar, damp)
        phi_bar = (rho_bar / rho_bar1) * phi_bar

        # Plane rotation to eliminate subdiagonal beta
        var rho = _hypot(rho_bar1, beta)
        if rho < 1e-30:
            break
        var cs = rho_bar1 / rho
        var sn = beta / rho
        var theta = sn * alpha
        rho_bar = -cs * alpha
        var phi = cs * phi_bar
        phi_bar = sn * phi_bar

        _add_into(x, 1.0, x, phi / rho, w)
        _add_into(w, 1.0, v, -theta / rho, w)

        anorm = _hypot(anorm, _hypot(alpha, beta))
        res_norm = _abs(phi_bar)
        # Stopping criteria on normal equation residual ||A^T r||
        var ar_norm = alpha * _abs(cs) * res_norm
        if res_norm <= tol * b_norm or (
            anorm > 0.0 and ar_norm <= tol * anorm * max(res_norm, 1e-30)
        ):
            break

    return SparseSolveResult[dtype](
        x^,
        res_norm <= tol * max(b_norm, 1.0) or it < limit,
        it,
        res_norm,
    )


# ===========================================================================
# 6. eigsh — Symmetric Sparse Eigenpairs (Reorthogonalized Lanczos)
# ===========================================================================


def eigsh[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    which: String = "LA",
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseEighResult[dtype]:
    """Compute `k` eigenvalues and eigenvectors of a real symmetric sparse matrix.

    Uses Lanczos iteration with full Gram-Schmidt reorthogonalization followed
    by dense `eigh` on the projected tridiagonal matrix.
    `which`: `"LA"` (largest algebraic), `"SA"` (smallest algebraic), or `"LM"`
    (largest magnitude).

    One unrestarted sweep of at most `max(2 k + 10, 40)` steps. `converged` is
    true when every pair has `||A v - lambda v|| <= tol |lambda|`; on a large
    matrix with clustered eigenvalues it often is not, and the pairs are then
    estimates. A Krylov space that ends before `k` steps leaves the missing
    pairs zero and `converged` false.
    """
    if a.nrows != a.ncols:
        raise Error("eigsh: matrix must be square")
    var n = a.nrows
    if k <= 0 or k > n:
        raise Error("eigsh: k must satisfy 1 <= k <= n")
    var ctx = a.context()
    if _needs_host(a):
        return eigsh(a.cpu(), k, which, tol, maxiter)._to(ctx)
    var cpu = DeviceContext.cpu()
    var m = min(n, max(2 * k + 10, min(n, 40)))
    if maxiter > 0 and maxiter < m:
        m = max(k, maxiter)

    var w = _start_vector[dtype](n, 37, 13, 97, 0.5, ctx)
    var basis = _Basis[dtype](m, n, ctx)
    basis.append(w, 1.0)
    var q = w.copy()

    var alphas = List[Float64](capacity=m)
    var betas = List[Float64](capacity=m)
    var steps = 0
    # The norm of what the last step left over, which bounds every pair.
    var residual = 0.0

    for j in range(m):
        spmv_into(a, q, w)
        # In exact arithmetic only the last two projections are nonzero;
        # removing all of them is the full reorthogonalization.
        var column = basis.orthogonalize(w)
        alphas.append(column[j])
        var beta = column[j + 1]
        steps = j + 1
        residual = beta
        if beta < 1e-12 or steps == m:
            break
        betas.append(beta)
        _scale_into(q, 1.0 / beta, w)
        basis.append(q, 1.0)

    # Build small steps x steps symmetric tridiagonal matrix T on CPU
    var t_vals = List[Float64](length=steps * steps, fill=0.0)
    for i in range(steps):
        t_vals[i * steps + i] = alphas[i]
        if i + 1 < steps and i < len(betas):
            t_vals[i * steps + (i + 1)] = betas[i]
            t_vals[(i + 1) * steps + i] = betas[i]
    var t_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), t_vals^, cpu
    )
    var eig_t = _dense_eigh(t_mat)
    var vals_t = eig_t.values.to_host()
    var vecs_t = eig_t.vectors.to_host()

    # Select k eigenpairs according to `which`
    var order = List[Int](capacity=steps)
    for i in range(steps):
        order.append(i)
    for i in range(steps):
        for j in range(i + 1, steps):
            var swap: Bool
            if which == "SA":
                swap = vals_t[order[j]] < vals_t[order[i]]
            elif which == "LM":
                swap = _abs(vals_t[order[j]]) > _abs(vals_t[order[i]])
            else:  # "LA"
                swap = vals_t[order[j]] > vals_t[order[i]]
            if swap:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var out_vals = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    # The whole space leaves nothing over but rounding.
    if steps == n:
        residual = 0.0
    var converged = steps >= k
    # Ritz vectors: V = Q S_k, n x k.
    var ritz = List[Float64](length=steps * k, fill=0.0)
    for col in range(min(k, steps)):
        var idx = order[col]
        out_vals[col] = Scalar[dtype](vals_t[idx])
        for j in range(steps):
            ritz[j * k + col] = vecs_t[j * steps + idx]
        # `||A v - theta v||` is this product exactly, for a Lanczos pair.
        var error = residual * _abs(vecs_t[(steps - 1) * steps + idx])
        converged = converged and error <= tol * _abs(vals_t[idx])

    var e_vals = Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_vals^, ctx)
    var e_vecs = basis.combine(ritz, k)
    return SparseEighResult[dtype](e_vals^, e_vecs^, converged)


# ===========================================================================
# 7. eigs — General Non-Symmetric Sparse Eigenvalues (Arnoldi)
# ===========================================================================


def _last_component(
    h: List[Float64], stride: Int, m: Int, re: Float64, im: Float64
) -> Float64:
    """`|y_m| / ||y||` for the eigenvector `y` of the leading `m x m` of an
    unreduced Hessenberg `h` at the eigenvalue `re + i im`.

    Fixing `y_m = 1`, row `i` of `H y = theta y` gives `y_{i-1}` from the
    entries after it.
    """
    var y_re = List[Float64](length=m, fill=0.0)
    var y_im = List[Float64](length=m, fill=0.0)
    y_re[m - 1] = 1.0
    var total = 1.0
    for i in range(m - 1, 0, -1):
        var s_re = re * y_re[i] - im * y_im[i]
        var s_im = re * y_im[i] + im * y_re[i]
        for j in range(i, m):
            s_re -= h[i * stride + j] * y_re[j]
            s_im -= h[i * stride + j] * y_im[j]
        var sub = h[i * stride + i - 1]
        y_re[i - 1] = s_re / sub
        y_im[i - 1] = s_im / sub
        total += y_re[i - 1] * y_re[i - 1] + y_im[i - 1] * y_im[i - 1]
    return 1.0 / _sqrt(total)


def eigs[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    which: String = "LM",
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseEigResult[dtype]:
    """Compute `k` eigenvalues of a general sparse matrix via Arnoldi iteration.

    One unrestarted sweep, as `eigsh`'s; `converged` is true when every value
    has a Ritz vector with `||A v - lambda v|| <= tol |lambda|`, and values
    past the end of the Krylov space are zero with `converged` false.
    """
    if a.nrows != a.ncols:
        raise Error("eigs: matrix must be square")
    var n = a.nrows
    if k <= 0 or k > n:
        raise Error("eigs: k must satisfy 1 <= k <= n")
    var ctx = a.context()
    if _needs_host(a):
        return eigs(a.cpu(), k, which, tol, maxiter)._to(ctx)
    var cpu = DeviceContext.cpu()
    var m = min(n, max(2 * k + 12, min(n, 40)))
    if maxiter > 0 and maxiter < m:
        m = max(k, maxiter)

    var w = _start_vector[dtype](n, 53, 7, 89, 0.3, ctx)
    var basis = _Basis[dtype](m, n, ctx)
    basis.append(w, 1.0)
    var q = w.copy()

    var h = List[Float64](length=m * m, fill=0.0)
    var steps = 0
    var residual = 0.0
    for j in range(m):
        spmv_into(a, q, w)
        var column = basis.orthogonalize(w)
        for i in range(j + 1):
            h[i * m + j] = column[i]
        var h_sub = column[j + 1]
        steps = j + 1
        if j + 1 < m:
            h[(j + 1) * m + j] = h_sub
        residual = h_sub
        if h_sub < 1e-12 or steps == m:
            break
        _scale_into(q, 1.0 / h_sub, w)
        basis.append(q, 1.0)

    # Extract leading steps x steps Hessenberg matrix
    var h_sub_vals = List[Float64](length=steps * steps, fill=0.0)
    for r in range(steps):
        for c in range(steps):
            h_sub_vals[r * steps + c] = h[r * m + c]
    var h_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), h_sub_vals^, cpu
    )
    var ev = _dense_eigvals(h_mat)
    var re_h = ev.re.to_host()
    var im_h = ev.im.to_host()

    var order = List[Int](capacity=steps)
    for i in range(steps):
        order.append(i)
    for i in range(steps):
        for j in range(i + 1, steps):
            var ri = re_h[order[i]]
            var ii = im_h[order[i]]
            var rj = re_h[order[j]]
            var ij = im_h[order[j]]
            var swap: Bool
            if which == "LR":
                swap = rj > ri
            elif which == "SR":
                swap = rj < ri
            elif which == "SM":
                swap = (rj * rj + ij * ij) < (ri * ri + ii * ii)
            else:  # "LM"
                swap = (rj * rj + ij * ij) > (ri * ri + ii * ii)
            if swap:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var out_re = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    var out_im = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    if steps == n:
        residual = 0.0
    var converged = steps >= k
    for i in range(min(k, steps)):
        var re = re_h[order[i]]
        var im = im_h[order[i]]
        out_re[i] = Scalar[dtype](re)
        out_im[i] = Scalar[dtype](im)
        if residual > 0.0:
            var error = residual * _last_component(h, m, steps, re, im)
            converged = converged and error <= tol * _hypot(re, im)
    return SparseEigResult[dtype](
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_re^, ctx),
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_im^, ctx),
        converged,
    )


# ===========================================================================
# 8. svds — Top-k Sparse Singular Triplets (Golub-Kahan-Lanczos)
# ===========================================================================


def svds[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseSVDResult[dtype]:
    """Compute the largest `k` singular values and singular vectors of `a`."""
    var m = a.nrows
    var n = a.ncols
    var mn = min(m, n)
    if k <= 0 or k > mn:
        raise Error("svds: k must satisfy 1 <= k <= min(nrows, ncols)")
    var ctx = a.context()
    if _needs_host(a):
        return svds(a.cpu(), k, tol, maxiter)._to(ctx)
    var cpu = DeviceContext.cpu()
    var at = a.transpose()
    var steps_max = min(mn, max(2 * k + 10, min(mn, 40)))
    if maxiter > 0 and maxiter < steps_max:
        steps_max = max(k, maxiter)

    var v = _start_vector[dtype](n, 41, 17, 83, 0.25, ctx)
    var u = _zeros_1d[dtype](m, ctx)
    var v_basis = _Basis[dtype](steps_max, n, ctx)
    var u_basis = _Basis[dtype](steps_max, m, ctx)
    v_basis.append(v, 1.0)

    var alphas = List[Float64](capacity=steps_max)
    var betas = List[Float64](capacity=steps_max)
    var steps = 0

    for j in range(steps_max):
        # The projections are the recurrence's own terms plus rounding, so
        # orthogonalizing against the whole basis covers both.
        spmv_into(a, v, u)
        var alpha = u_basis.orthogonalize(u)[j]
        alphas.append(alpha)
        _scale_into(u, 1.0 / alpha if alpha > 1e-12 else 0.0, u)
        u_basis.append(u, 1.0)
        steps = j + 1
        if steps == steps_max:
            break

        spmv_into(at, u, v)
        var beta = v_basis.orthogonalize(v)[j + 1]
        if beta < 1e-12:
            break
        betas.append(beta)
        _scale_into(v, 1.0 / beta, v)
        v_basis.append(v, 1.0)

    # Build steps x steps upper bidiagonal matrix B on CPU and compute dense SVD
    var b_vals = List[Float64](length=steps * steps, fill=0.0)
    for i in range(steps):
        b_vals[i * steps + i] = alphas[i]
        if i + 1 < steps and i < len(betas):
            b_vals[i * steps + (i + 1)] = betas[i]
    var b_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), b_vals^, cpu
    )
    var b_svd = _dense_svd(b_mat)
    var bu = b_svd.u.to_host()
    var bs = b_svd.s.to_host()
    var bv = b_svd.v.to_host()

    # Top-k singular triplets (dense SVD returns singular values descending)
    var s_out = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    var u_weights = List[Float64](length=steps * k, fill=0.0)
    var v_weights = List[Float64](length=steps * k, fill=0.0)
    for idx in range(min(k, steps)):
        s_out[idx] = Scalar[dtype](bs[idx])
        for j in range(steps):
            u_weights[j * k + idx] = bu[j * steps + idx]
            v_weights[j * k + idx] = bv[j * steps + idx]

    _ = tol
    return SparseSVDResult[dtype](
        u_basis.combine(u_weights, k),
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), s_out^, ctx),
        v_basis.combine(v_weights, k, by_row=True),
    )


# ===========================================================================
# 9. Direct Sparse LU (`splu`, `SparseLU`, `spsolve`) with RCM + Partial Pivot
# ===========================================================================


struct SparseLU[dtype: DType](Movable, Writable):
    """Sparse LU factorization `P A_perm = L U` with reusable `.solve(b)`.

    Applies Reverse Cuthill-McKee (RCM) bandwidth-reducing permutation before
    left-looking sparse Gaussian elimination with partial pivoting.
    """

    var n: Int
    var perm: List[Int]
    var inv_perm: List[Int]
    var piv: List[Int]
    var l_indptr: List[Int]
    var l_indices: List[Int]
    var l_data: List[Float64]
    var u_indptr: List[Int]
    var u_indices: List[Int]
    var u_data: List[Float64]

    def __init__(
        out self,
        n: Int,
        var perm: List[Int],
        var inv_perm: List[Int],
        var piv: List[Int],
        var l_indptr: List[Int],
        var l_indices: List[Int],
        var l_data: List[Float64],
        var u_indptr: List[Int],
        var u_indices: List[Int],
        var u_data: List[Float64],
    ):
        self.n = n
        self.perm = perm^
        self.inv_perm = inv_perm^
        self.piv = piv^
        self.l_indptr = l_indptr^
        self.l_indices = l_indices^
        self.l_data = l_data^
        self.u_indptr = u_indptr^
        self.u_indices = u_indices^
        self.u_data = u_data^

    def solve[
        B: TensorLike
    ](self, b: B) raises -> Dynamic[Self.dtype, 1] where (
        B.dtype == Self.dtype and B.rank == 1
    ):
        """Solve `A x = b` using the cached sparse LU factors."""
        if b.size() != self.n:
            raise Error("SparseLU.solve: RHS length mismatch")
        var ctx = b.context()
        var b_h = b.to_host()
        var n = self.n

        # Apply symmetric RCM permutation + row pivots
        var y = List[Float64](length=n, fill=0.0)
        for i in range(n):
            y[i] = Float64(b_h[self.perm[i]])
        for k in range(n):
            var pk = self.piv[k]
            if pk != k:
                var tmp = y[k]
                y[k] = y[pk]
                y[pk] = tmp

        # Forward solve L y = P b (column-oriented unit lower triangular L)
        for k in range(n):
            var yk = y[k]
            if yk != 0.0:
                for p in range(self.l_indptr[k], self.l_indptr[k + 1]):
                    y[self.l_indices[p]] -= self.l_data[p] * yk

        # Backward solve U x_perm = y (column-oriented upper triangular U)
        for step in range(n):
            var k = n - 1 - step
            var s = self.u_indptr[k]
            var e = self.u_indptr[k + 1]
            # Diagonal is stored as the last entry in column k of U
            var diag = self.u_data[e - 1]
            var xk = y[k] / diag
            y[k] = xk
            for p in range(s, e - 1):
                y[self.u_indices[p]] -= self.u_data[p] * xk

        # Unpermute back to original ordering
        var x = List[Scalar[Self.dtype]](length=n, fill=Scalar[Self.dtype](0))
        for i in range(n):
            x[self.perm[i]] = Scalar[Self.dtype](y[i])
        return Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](n)), x^, ctx)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _rcm_ordering(
    n: Int, indptr: List[Int32], indices: List[Int32]
) -> List[Int]:
    """Reverse Cuthill-McKee bandwidth-reducing ordering of `A + A^T`."""
    # Build symmetric adjacency list
    var adj = List[List[Int]](capacity=n)
    for _ in range(n):
        adj.append(List[Int]())
    for r in range(n):
        for p in range(Int(indptr[r]), Int(indptr[r + 1])):
            var c = Int(indices[p])
            if c != r:
                adj[r].append(c)
                adj[c].append(r)

    var visited = List[Bool](length=n, fill=False)
    var order = List[Int](capacity=n)
    var queue = List[Int](capacity=n)

    for start_scan in range(n):
        if visited[start_scan]:
            continue
        # Pick min-degree unvisited node as pseudo-peripheral start
        var best = start_scan
        var best_deg = len(adj[start_scan])
        for u in range(start_scan + 1, n):
            if not visited[u] and len(adj[u]) < best_deg:
                best = u
                best_deg = len(adj[u])
        visited[best] = True
        queue.clear()
        queue.append(best)
        var head = 0
        while head < len(queue):
            var u = queue[head]
            head += 1
            order.append(u)
            # Collect unvisited neighbors sorted by ascending degree
            var nbrs = List[Int]()
            for idx in range(len(adj[u])):
                var v = adj[u][idx]
                if not visited[v]:
                    visited[v] = True
                    nbrs.append(v)
            for a in range(1, len(nbrs)):
                var key = nbrs[a]
                var key_deg = len(adj[key])
                var b = a - 1
                while b >= 0 and len(adj[nbrs[b]]) > key_deg:
                    nbrs[b + 1] = nbrs[b]
                    b -= 1
                nbrs[b + 1] = key
            for idx in range(len(nbrs)):
                queue.append(nbrs[idx])

    # Reverse for RCM
    var perm = List[Int](length=n, fill=0)
    for i in range(n):
        perm[i] = order[n - 1 - i]
    return perm^


def splu[dtype: DType](a: CSRMatrix[dtype]) raises -> SparseLU[dtype]:
    """Compute a direct sparse LU factorization with RCM ordering and partial pivoting.
    """
    if a.nrows != a.ncols:
        raise Error("splu: matrix must be square")
    var n = a.nrows
    var h_ptr = a.indptr.to_host()
    var h_idx = a.indices.to_host()
    var h_val = a.data.to_host()

    var perm = _rcm_ordering(n, h_ptr, h_idx)
    var inv_perm = List[Int](length=n, fill=0)
    for i in range(n):
        inv_perm[perm[i]] = i

    # Permute A into column buckets (CSC of P_rcm A P_rcm^T)
    var col_rows = List[List[Int]](capacity=n)
    var col_vals = List[List[Float64]](capacity=n)
    for _ in range(n):
        col_rows.append(List[Int]())
        col_vals.append(List[Float64]())
    for r in range(n):
        var nr = inv_perm[r]
        for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
            var nc = inv_perm[Int(h_idx[p])]
            col_rows[nc].append(nr)
            col_vals[nc].append(Float64(h_val[p]))

    var l_indptr = List[Int](length=n + 1, fill=0)
    var l_indices = List[Int]()
    var l_data = List[Float64]()
    var u_indptr = List[Int](length=n + 1, fill=0)
    var u_indices = List[Int]()
    var u_data = List[Float64]()
    var piv = List[Int](length=n, fill=0)

    # Sparse workspace accumulator (dense SPA + touched-row list)
    var x = List[Float64](length=n, fill=0.0)
    var mark = List[Int](length=n, fill=-1)
    var touched = List[Int]()

    for k in range(n):
        touched.clear()
        # Load column k of permuted A into SPA
        for p in range(len(col_rows[k])):
            var r = col_rows[k][p]
            if mark[r] != k:
                mark[r] = k
                x[r] = col_vals[k][p]
                touched.append(r)
            else:
                x[r] += col_vals[k][p]

        # Apply previous row pivots 0..k-1 to column k
        for j in range(k):
            var pj = piv[j]
            if pj != j:
                var has_j = mark[j] == k
                var has_p = mark[pj] == k
                if has_j or has_p:
                    var vj = x[j] if has_j else 0.0
                    var vp = x[pj] if has_p else 0.0
                    if not has_j:
                        mark[j] = k
                        touched.append(j)
                    if not has_p:
                        mark[pj] = k
                        touched.append(pj)
                    x[j] = vp
                    x[pj] = vj

        # Left-looking sparse triangular solve L[0:k, 0:k] u = a_k
        for j in range(k):
            if mark[j] == k and x[j] != 0.0:
                var xj = x[j]
                for p in range(l_indptr[j], l_indptr[j + 1]):
                    var r = l_indices[p]
                    if mark[r] != k:
                        mark[r] = k
                        x[r] = -l_data[p] * xj
                        touched.append(r)
                    else:
                        x[r] -= l_data[p] * xj

        # Partial pivoting among rows >= k
        var piv_row = k
        var max_val = _abs(x[k]) if mark[k] == k else 0.0
        for idx in range(len(touched)):
            var r = touched[idx]
            if r > k:
                var av = _abs(x[r])
                if av > max_val:
                    max_val = av
                    piv_row = r
        if max_val < 1e-30:
            raise Error("splu: matrix is numerically singular at column ", k)
        piv[k] = piv_row

        if piv_row != k:
            # Swap entries in x
            var vk = x[k] if mark[k] == k else 0.0
            var vp = x[piv_row]
            if mark[k] != k:
                mark[k] = k
                touched.append(k)
            x[k] = vp
            x[piv_row] = vk
            # Swap rows k and piv_row in already-computed columns of L
            for p in range(len(l_indices)):
                if l_indices[p] == k:
                    l_indices[p] = piv_row
                elif l_indices[p] == piv_row:
                    l_indices[p] = k

        var diag = x[k]
        # Store U[:, k] (strictly upper rows < k, then diagonal k last)
        for idx in range(len(touched)):
            var r = touched[idx]
            if r < k and x[r] != 0.0:
                u_indices.append(r)
                u_data.append(x[r])
        u_indices.append(k)
        u_data.append(diag)
        u_indptr[k + 1] = len(u_indices)

        # Store L[:, k] (rows > k divided by pivot diag)
        for idx in range(len(touched)):
            var r = touched[idx]
            if r > k and x[r] != 0.0:
                l_indices.append(r)
                l_data.append(x[r] / diag)
        l_indptr[k + 1] = len(l_indices)

    return SparseLU[dtype](
        n,
        perm^,
        inv_perm^,
        piv^,
        l_indptr^,
        l_indices^,
        l_data^,
        u_indptr^,
        u_indices^,
        u_data^,
    )


def spsolve[
    dtype: DType, B: TensorLike
](a: CSRMatrix[dtype], b: B) raises -> Dynamic[dtype, 1] where (
    B.dtype == dtype and B.rank == 1
):
    """Direct sparse linear solver `A x = b` via RCM-ordered sparse LU."""
    var lu = splu(a)
    return lu.solve(b)
