"""Interpolation of scattered data: `NearestNDInterpolator`, `griddata` and
`RBFInterpolator`, SciPy's.

**Tier 2.**

- `NearestNDInterpolator` is `numax.spatial.KDTree` over the data sites
  and a gather of the values at each query's nearest site, both on the
  data's device.
- `griddata` is SciPy's front door; `method="nearest"` is the
  interpolator above. `"linear"` and `"cubic"` interpolate on a Delaunay
  triangulation of the sites, which numax does not build (the Qhull
  family is out of scope), so they raise and say so.
- `RBFInterpolator` is SciPy's radial basis function interpolant: `f(x) =
  sum_j a_j phi(|x - y_j| eps) + sum_p b_p P_p(x_hat)`, with the
  polynomial tail of degree `degree` in coordinates shifted and scaled to
  `[-1, 1]` and the augmented system `[[K + S, P], [P^T, 0]] [a; b] = [d;
  0]` solved dense. SciPy's eight kernels, its default degrees, the same
  shift and scale. The system is assembled on the data's device, one lane
  per entry, and factored by `numax.linalg`'s run-time-order LU; an
  evaluation is one lane per query point summing over the sites.
  SciPy's `neighbors=` (a local interpolant through a `KDTree`) is not
  taken, so the solve is `O(n^3)` in the number of sites.

## The MAX gate

Nothing: MAX has neither a nearest-neighbor interpolator nor radial basis
functions. **Extend.**
"""

from layout import Coord, coord_to_index_list
from layout.layout import row_major
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext
from std.math import exp as _exp, log as _log, nan as _nan, sqrt as _sqrt

from ..core.tensorlike import TensorLike
from ..core.tensor import Dynamic, _dyn_shape, _same_order, asarray, copy
from ..linalg.lu import _lu_factor_runtime
from ..spatial.geometry import Delaunay
from ..spatial.kdtree import KDTree


def _target[gpu: Bool]() -> StaticString:
    comptime if gpu:
        return "gpu"
    else:
        return "cpu"


struct NearestNDInterpolator[dtype: DType, gpu: Bool = False](Movable):
    """The value at the nearest data site, in any number of dimensions.
    `scipy.interpolate.NearestNDInterpolator(x, y)`."""

    var tree: KDTree[Self.dtype, Self.gpu]
    var values: Dynamic[Self.dtype, 1]

    def __init__[
        X: TensorLike, Y: TensorLike
    ](out self, x: X, y: Y) raises where (
        X.dtype == Self.dtype
        and Y.dtype == Self.dtype
        and X.LayoutType.rank == 2
        and Y.LayoutType.rank == 1
        and Self.dtype.is_floating_point()
    ):
        """Index the data sites.

        Parameters:
            X: The tensor type of `x`, `n x k`.
            Y: The tensor type of `y`, `n`.

        Args:
            x: The data sites, one per row.
            y: The values at them.

        Raises:
            If `x` and `y` differ in length, or the tree build fails.
        """
        if x.dim_at(0) != y.size():
            raise Error(
                "NearestNDInterpolator: ",
                x.dim_at(0),
                " sites for ",
                y.size(),
                " values",
            )
        self.tree = KDTree[Self.dtype, Self.gpu](x)
        self.values = rebind_var[Dynamic[Self.dtype, 1]](
            _same_order(y, row_major(_dyn_shape[1](y.size())))
        )

    def __call__[
        Q: TensorLike
    ](self, xi: Q) raises -> Dynamic[Self.dtype, 1] where (
        Q.dtype == Self.dtype
        and Q.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """The interpolated values at the rows of `xi`.

        Parameters:
            Q: The tensor type of `xi`, `m x k`.

        Args:
            xi: The query points, on the data's device.

        Returns:
            The value at each point's nearest site.

        Raises:
            If the query or the gather fails.
        """
        var found = self.tree.query[1](xi)
        var m = xi.dim_at(0)
        var ctx = self.values.context()
        var out = Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](m)), ctx)
        var ip = found.indices.tile()
        var vp = self.values.tile()
        var op = out.tile()

        @always_inline
        def gather[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var ip, var vp, var op}:
            var i = coord_to_index_list(coord)[0]
            op.unsafe_ptr()[unsafe_offset=i] = vp.unsafe_ptr()[
                unsafe_offset=Int(ip.unsafe_ptr()[unsafe_offset=i])
            ]

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            gather, Coord(m), ctx
        )
        ctx.synchronize()
        _ = found^
        return out^


def griddata[
    P: TensorLike, V: TensorLike, X: TensorLike, gpu: Bool = False
](
    points: P, values: V, xi: X, method: StaticString = "linear"
) raises -> Dynamic[P.dtype, 1] where (
    P.dtype.is_floating_point()
    and V.dtype == P.dtype
    and X.dtype == P.dtype
    and P.LayoutType.rank == 2
    and V.LayoutType.rank == 1
    and X.LayoutType.rank == 2
):
    """Interpolate scattered data at the points `xi`.
    `scipy.interpolate.griddata(points, values, xi, method)`.

    `method="nearest"` is `NearestNDInterpolator(points, values)(xi)`.
    `"linear"` and `"cubic"` -- SciPy's default is `"linear"` -- interpolate
    on a Delaunay triangulation, which numax does not build, and raise;
    `RBFInterpolator` is the smooth scattered interpolant numax has.

    Parameters:
        P: The tensor type of `points`, `n x k`.
        V: The tensor type of `values`, `n`.
        X: The tensor type of `xi`, `m x k`.
        gpu: Whether the index queries and the gather run on the device.

    Args:
        points: The data sites.
        values: The values at them.
        xi: The query points.
        method: `"nearest"`; `"linear"` and `"cubic"` raise.

    Returns:
        The interpolated values.

    Raises:
        For `"linear"` or `"cubic"`, an unknown method, or a failure in
        the interpolator.
    """
    if method == "nearest":
        var interpolator = NearestNDInterpolator[P.dtype, gpu](points, values)
        return interpolator(xi)
    if method == "linear":
        var interpolator = LinearNDInterpolator[P.dtype](points, values)
        return interpolator(xi)
    if method == "cubic":
        var interpolator = CloughTocher2DInterpolator[P.dtype](points, values)
        return interpolator(xi)
    raise Error(
        "griddata: method must be 'nearest', 'linear', or 'cubic', got '",
        method,
        "'",
    )


comptime _LINEAR = 0
comptime _THIN_PLATE = 1
comptime _CUBIC = 2
comptime _QUINTIC = 3
comptime _MULTIQUADRIC = 4
comptime _INVERSE_MULTIQUADRIC = 5
comptime _INVERSE_QUADRATIC = 6
comptime _GAUSSIAN = 7


def _kernel_code(kernel: StaticString) raises -> Int:
    if kernel == "linear":
        return _LINEAR
    if kernel == "thin_plate_spline":
        return _THIN_PLATE
    if kernel == "cubic":
        return _CUBIC
    if kernel == "quintic":
        return _QUINTIC
    if kernel == "multiquadric":
        return _MULTIQUADRIC
    if kernel == "inverse_multiquadric":
        return _INVERSE_MULTIQUADRIC
    if kernel == "inverse_quadratic":
        return _INVERSE_QUADRATIC
    if kernel == "gaussian":
        return _GAUSSIAN
    raise Error("RBFInterpolator: unknown kernel '", kernel, "'")


def _min_degree(code: Int) -> Int:
    """SciPy's `_NAME_TO_MIN_DEGREE`: the degree below which the
    interpolant is not guaranteed well posed; `-1` for the positive
    definite kernels."""
    if code == _MULTIQUADRIC or code == _LINEAR:
        return 0
    if code == _THIN_PLATE or code == _CUBIC:
        return 1
    if code == _QUINTIC:
        return 2
    return -1


@always_inline
def _phi[
    dtype: DType
](r: Scalar[dtype], code: Int) -> Scalar[dtype] where dtype.is_floating_point():
    """SciPy's kernel functions of the scaled distance `r`."""
    var one = Scalar[dtype](1)
    if code == _LINEAR:
        return -r
    if code == _THIN_PLATE:
        if r == Scalar[dtype](0):
            return Scalar[dtype](0)
        return r * r * _log(r)
    if code == _CUBIC:
        return r * r * r
    if code == _QUINTIC:
        return -(r * r * r * r * r)
    if code == _MULTIQUADRIC:
        return -_sqrt(r * r + one)
    if code == _INVERSE_MULTIQUADRIC:
        return one / _sqrt(r * r + one)
    if code == _INVERSE_QUADRATIC:
        return one / (r * r + one)
    return _exp(-(r * r))


def _monomials(ndim: Int, degree: Int) -> List[Int]:
    """SciPy's `_monomial_powers`: every exponent vector of total degree at
    most `degree`, flattened row by row, `ndim` entries each."""
    var out = List[Int]()
    if degree < 0:
        return out^
    # Combinations with replacement of `deg` variables, lexicographic.
    for deg in range(degree + 1):
        var combo = List[Int](length=deg, fill=0)
        while True:
            var row = List[Int](length=ndim, fill=0)
            for v in combo:
                row[v] += 1
            for e in row:
                out.append(e)
            if deg == 0:
                break
            var i = deg - 1
            while i >= 0 and combo[i] == ndim - 1:
                i -= 1
            if i < 0:
                break
            combo[i] += 1
            for j in range(i + 1, deg):
                combo[j] = combo[i]
    return out^


struct RBFInterpolator[dtype: DType, gpu: Bool = False](Movable):
    """A radial basis function interpolant of scattered data, SciPy's
    `scipy.interpolate.RBFInterpolator(y, d, kernel, epsilon, smoothing,
    degree)`; the module docstring has the system."""

    var sites: Dynamic[Self.dtype, 2]
    """The data sites, `n x k`."""
    var coefficients: Dynamic[Self.dtype, 1]
    """The `n` kernel weights, then the polynomial tail's."""
    var powers: Dynamic[DType.int64, 1]
    """The tail's exponent vectors, `k` per monomial."""
    var shift: Dynamic[Self.dtype, 1]
    var scale: Dynamic[Self.dtype, 1]
    var code: Int
    var epsilon: Float64
    var monomials: Int

    def __init__[
        Y: TensorLike, D: TensorLike
    ](
        out self,
        y: Y,
        d: D,
        kernel: StaticString = "thin_plate_spline",
        epsilon: Float64 = 1.0,
        smoothing: Float64 = 0.0,
        degree: Int = -2,
    ) raises where (
        Y.dtype == Self.dtype
        and D.dtype == Self.dtype
        and Y.LayoutType.rank == 2
        and D.LayoutType.rank == 1
        and Self.dtype.is_floating_point()
    ):
        """Fit the interpolant.

        Parameters:
            Y: The tensor type of `y`, `n x k`.
            D: The tensor type of `d`, `n`.

        Args:
            y: The data sites, one per row.
            d: The values at them.
            kernel: `"thin_plate_spline"` (SciPy's default), `"linear"`,
                `"cubic"`, `"quintic"`, `"multiquadric"`,
                `"inverse_multiquadric"`, `"inverse_quadratic"` or
                `"gaussian"`.
            epsilon: The shape parameter the distances are scaled by;
                SciPy fixes `1` for the scale-invariant kernels and
                requires it for the others.
            smoothing: Added to the kernel matrix's diagonal; `0`
                interpolates.
            degree: The polynomial tail's degree, `-1` for none; SciPy's
                default, `max(min_degree, 0)`, when below `-1`.

        Raises:
            On an unknown kernel, mismatched lengths, fewer sites than
            monomials, a singular system, or a device failure.
        """
        var code = _kernel_code(kernel)
        var n = y.dim_at(0)
        var k = y.dim_at(1)
        if d.size() != n:
            raise Error(
                "RBFInterpolator: ", n, " sites for ", d.size(), " values"
            )
        var deg = degree if degree >= -1 else max(_min_degree(code), 0)
        var powers_host = _monomials(k, deg)
        var q = len(powers_host) // k if k > 0 else 0
        if n < q:
            raise Error(
                "RBFInterpolator: at least ",
                q,
                " data points are required for a degree-",
                deg,
                " tail in ",
                k,
                " dimensions",
            )
        var ctx = y.context()
        var sites = rebind_var[Dynamic[Self.dtype, 2]](
            _same_order(y, row_major(_dyn_shape[2](n, k)))
        )
        var values = rebind_var[Dynamic[Self.dtype, 1]](
            _same_order(d, row_major(_dyn_shape[1](n)))
        )
        var shift = Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](k)), ctx)
        var scale = Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](k)), ctx)
        var sp = sites.tile()
        var hp = shift.tile()
        var cp = scale.tile()

        # The polynomial domain, shifted and scaled into `[-1, 1]` per
        # dimension, a zero spread replaced by one: SciPy's.
        @always_inline
        def bounds[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var sp, var hp, var cp, var n, var k}:
            var dd = coord_to_index_list(coord)[0]
            var lo = sp.unsafe_ptr()[unsafe_offset=dd]
            var hi = lo
            for i in range(1, n):
                var v = sp.unsafe_ptr()[unsafe_offset=i * k + dd]
                lo = min(lo, v)
                hi = max(hi, v)
            hp.unsafe_ptr()[unsafe_offset=dd] = (hi + lo) / Scalar[Self.dtype](
                2
            )
            var s = (hi - lo) / Scalar[Self.dtype](2)
            cp.unsafe_ptr()[unsafe_offset=dd] = (
                Scalar[Self.dtype](1) if s == Scalar[Self.dtype](0) else s
            )

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            bounds, Coord(k), ctx
        )
        ctx.synchronize()
        var ph = List[Scalar[DType.int64]](capacity=max(len(powers_host), 1))
        for e in powers_host:
            ph.append(Int64(e))
        if len(ph) == 0:
            ph.append(0)
        var powers = asarray(ph^, ctx)
        var size = n + q
        var lhs = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](size, size)), ctx
        )
        var rhs = Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](size)), ctx)
        var lp = lhs.tile()
        var rp = rhs.tile()
        var pp = powers.tile()
        var vp = values.tile()
        var eps = Scalar[Self.dtype](epsilon)
        var smooth = Scalar[Self.dtype](smoothing)

        @always_inline
        def assemble[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var sp,
            var hp,
            var cp,
            var lp,
            var rp,
            var pp,
            var vp,
            var eps,
            var smooth,
            var n,
            var k,
            var size,
            var code,
        }:
            var e = coord_to_index_list(coord)[0]
            var i = e // size
            var j = e % size
            var value = Scalar[Self.dtype](0)
            if i < n and j < n:
                var acc = Scalar[Self.dtype](0)
                for c in range(k):
                    var diff = (
                        sp.unsafe_ptr()[unsafe_offset=i * k + c]
                        - sp.unsafe_ptr()[unsafe_offset=j * k + c]
                    ) * eps
                    acc += diff * diff
                value = _phi[Self.dtype](_sqrt(acc), code)
                if i == j:
                    value += smooth
            elif i < n or j < n:
                var site = i if i < n else j
                var mono = j - n if i < n else i - n
                var term = Scalar[Self.dtype](1)
                for c in range(k):
                    var xhat = (
                        sp.unsafe_ptr()[unsafe_offset=site * k + c]
                        - hp.unsafe_ptr()[unsafe_offset=c]
                    ) / cp.unsafe_ptr()[unsafe_offset=c]
                    for _ in range(
                        Int(pp.unsafe_ptr()[unsafe_offset=mono * k + c])
                    ):
                        term *= xhat
                value = term
            lp.unsafe_ptr()[unsafe_offset=e] = value
            if j == 0:
                rp.unsafe_ptr()[unsafe_offset=i] = vp.unsafe_ptr()[
                    unsafe_offset=i
                ] if i < n else Scalar[Self.dtype](0)

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            assemble, Coord(size * size), ctx
        )
        ctx.synchronize()
        var factor = _lu_factor_runtime[Self.dtype, Self.gpu](lhs)
        if factor.singular():
            raise Error(
                "RBFInterpolator: the system is singular; the polynomial"
                " matrix may not have full column rank"
            )
        self.coefficients = factor.solve(rhs)
        self.sites = sites^
        self.powers = powers^
        self.shift = shift^
        self.scale = scale^
        self.code = code
        self.epsilon = epsilon
        self.monomials = q

    def __call__[
        Q: TensorLike
    ](self, x: Q) raises -> Dynamic[Self.dtype, 1] where (
        Q.dtype == Self.dtype
        and Q.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """The interpolant at the rows of `x`.

        Parameters:
            Q: The tensor type of `x`, `m x k`.

        Args:
            x: The query points, on the data's device.

        Returns:
            The interpolated values.

        Raises:
            If `x` has the wrong width, or a device operation fails.
        """
        var n = self.sites.dim[0]()
        var k = self.sites.dim[1]()
        if x.dim_at(1) != k:
            raise Error(
                "RBFInterpolator: x has ", x.dim_at(1), " columns for ", k
            )
        var m = x.dim_at(0)
        var ctx = self.sites.context()
        var xs = rebind_var[Dynamic[Self.dtype, 2]](
            _same_order(x, row_major(_dyn_shape[2](m, k)))
        )
        var out = Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](m)), ctx)
        var xp = xs.tile()
        var sp = self.sites.tile()
        var ap = self.coefficients.tile()
        var pp = self.powers.tile()
        var hp = self.shift.tile()
        var cp = self.scale.tile()
        var op = out.tile()
        var eps = Scalar[Self.dtype](self.epsilon)
        var code = self.code
        var q = self.monomials

        @always_inline
        def evaluate[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var xp,
            var sp,
            var ap,
            var pp,
            var hp,
            var cp,
            var op,
            var eps,
            var code,
            var q,
            var n,
            var k,
        }:
            var i = coord_to_index_list(coord)[0]
            var total = Scalar[Self.dtype](0)
            for j in range(n):
                var acc = Scalar[Self.dtype](0)
                for c in range(k):
                    var diff = (
                        xp.unsafe_ptr()[unsafe_offset=i * k + c]
                        - sp.unsafe_ptr()[unsafe_offset=j * k + c]
                    ) * eps
                    acc += diff * diff
                total += ap.unsafe_ptr()[unsafe_offset=j] * _phi[Self.dtype](
                    _sqrt(acc), code
                )
            for p in range(q):
                var term = Scalar[Self.dtype](1)
                for c in range(k):
                    var xhat = (
                        xp.unsafe_ptr()[unsafe_offset=i * k + c]
                        - hp.unsafe_ptr()[unsafe_offset=c]
                    ) / cp.unsafe_ptr()[unsafe_offset=c]
                    for _ in range(
                        Int(pp.unsafe_ptr()[unsafe_offset=p * k + c])
                    ):
                        term *= xhat
                total += ap.unsafe_ptr()[unsafe_offset=n + p] * term
            op.unsafe_ptr()[unsafe_offset=i] = total

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            evaluate, Coord(m), ctx
        )
        ctx.synchronize()
        _ = xs^
        return out^


struct LinearNDInterpolator[dtype: DType](Movable):
    """Piecewise linear barycentric interpolator over a 2D or 3D Delaunay
    triangulation. `scipy.interpolate.LinearNDInterpolator(points, values)`."""

    var tri: Delaunay[Self.dtype]
    var values: List[Float64]
    var fill_value: Float64

    def __init__[
        P: TensorLike, V: TensorLike
    ](
        out self,
        points: P,
        values: V,
        fill_value: Float64 = _nan[DType.float64](),
    ) raises where (
        P.dtype == Self.dtype
        and V.dtype == Self.dtype
        and P.LayoutType.rank == 2
        and V.LayoutType.rank == 1
        and Self.dtype.is_floating_point()
    ):
        """Triangulate `points` and store sample `values`.

        Args:
            points: `n x d` (`d` in `{2, 3}`) sample coordinates.
            values: `n` sample values.
            fill_value: Value returned for query points outside the convex hull
                (default `nan`).

        Raises:
            If dimensions mismatch or Delaunay triangulation fails.
        """
        if points.dim_at(0) != values.size():
            raise Error(
                "LinearNDInterpolator: ",
                points.dim_at(0),
                " sites for ",
                values.size(),
                " values",
            )
        self.tri = Delaunay[Self.dtype](points)
        var vh = values.to_host()
        self.values = List[Float64](capacity=len(vh))
        for i in range(len(vh)):
            self.values.append(Float64(vh[i]))
        self.fill_value = fill_value

    def __call__[
        Q: TensorLike
    ](self, xi: Q) raises -> Dynamic[Self.dtype, 1] where (
        Q.dtype == Self.dtype
        and Q.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """Evaluate the piecewise linear interpolant at the rows of `xi`."""
        var d = self.tri.ndim
        if xi.dim_at(1) != d:
            raise Error(
                "LinearNDInterpolator: xi has ",
                xi.dim_at(1),
                " columns, expected ",
                d,
            )
        var m = xi.dim_at(0)
        var xh = xi.to_host()
        var sh = self.tri.simplices.to_host()
        var out_h = List[Scalar[Self.dtype]](capacity=m)
        for i in range(m):
            var qx = Float64(xh[i * d])
            var qy = Float64(xh[i * d + 1])
            var qz = Float64(xh[i * d + 2]) if d == 3 else 0.0
            var loc = self.tri.locate_point(qx, qy, qz)
            var sidx = loc[0]
            if sidx < 0:
                out_h.append(Scalar[Self.dtype](self.fill_value))
            else:
                var val = (
                    loc[1] * self.values[Int(sh[sidx * (d + 1)])]
                    + loc[2] * self.values[Int(sh[sidx * (d + 1) + 1])]
                    + loc[3] * self.values[Int(sh[sidx * (d + 1) + 2])]
                )
                if d == 3:
                    val += loc[4] * self.values[Int(sh[sidx * 4 + 3])]
                out_h.append(Scalar[Self.dtype](val))
        return asarray(out_h^, self.tri.points.context())


def _solve_small_linear(
    mut a: List[Float64], mut b: List[Float64], n: Int
) -> Bool:
    """In-place Gaussian elimination with partial pivoting for `n x n` system.
    """
    for k in range(n):
        var piv = k
        var best = abs(a[k * n + k])
        for i in range(k + 1, n):
            var v = abs(a[i * n + k])
            if v > best:
                best = v
                piv = i
        if best < 1e-13:
            return False
        if piv != k:
            for j in range(k, n):
                var tmp = a[k * n + j]
                a[k * n + j] = a[piv * n + j]
                a[piv * n + j] = tmp
            var tb = b[k]
            b[k] = b[piv]
            b[piv] = tb
        var inv_diag = 1.0 / a[k * n + k]
        for i in range(k + 1, n):
            var factor = a[i * n + k] * inv_diag
            for j in range(k, n):
                a[i * n + j] -= factor * a[k * n + j]
            b[i] -= factor * b[k]
    for i in range(n - 1, -1, -1):
        var s = b[i]
        for j in range(i + 1, n):
            s -= a[i * n + j] * b[j]
        b[i] = s / a[i * n + i]
    return True


def _estimate_gradients_2d(
    px: List[Float64],
    py: List[Float64],
    vals: List[Float64],
    simplices: List[Int64],
    nsimp: Int,
) -> Tuple[List[Float64], List[Float64]]:
    """Estimate `(df/dx, df/dy)` at each 2D vertex via local weighted quadratic
    least squares (falling back to linear plane fit when `< 5` neighbors)."""
    var n = len(px)
    # Build 1-ring adjacency lists.
    var adj = List[List[Int]](capacity=n)
    for _ in range(n):
        adj.append(List[Int]())
    for t in range(nsimp):
        var v0 = Int(simplices[3 * t])
        var v1 = Int(simplices[3 * t + 1])
        var v2 = Int(simplices[3 * t + 2])
        var pairs = List[Tuple[Int, Int]]()
        pairs.append((v0, v1))
        pairs.append((v1, v0))
        pairs.append((v1, v2))
        pairs.append((v2, v1))
        pairs.append((v2, v0))
        pairs.append((v0, v2))
        for p in range(6):
            var u = pairs[p][0]
            var v = pairs[p][1]
            var found = False
            for k in range(len(adj[u])):
                if adj[u][k] == v:
                    found = True
                    break
            if not found:
                adj[u].append(v)

    var gx = List[Float64](length=n, fill=0.0)
    var gy = List[Float64](length=n, fill=0.0)
    for i in range(n):
        # Gather 1-ring; expand to 2-ring if fewer than 6 neighbors.
        var nbrs = List[Int]()
        for k in range(len(adj[i])):
            nbrs.append(adj[i][k])
        if len(nbrs) < 6:
            var one_ring_len = len(nbrs)
            for k in range(one_ring_len):
                var u = nbrs[k]
                for m in range(len(adj[u])):
                    var w = adj[u][m]
                    if w == i:
                        continue
                    var seen = False
                    for q in range(len(nbrs)):
                        if nbrs[q] == w:
                            seen = True
                            break
                    if not seen:
                        nbrs.append(w)

        var xi = px[i]
        var yi = py[i]
        var fi = vals[i]
        var solved = False

        # Try 5-parameter local quadratic fit (exact for any quadratic!).
        if len(nbrs) >= 5:
            var a5 = List[Float64](length=25, fill=0.0)
            var b5 = List[Float64](length=5, fill=0.0)
            var basis = List[Float64](length=5, fill=0.0)
            for k in range(len(nbrs)):
                var j = nbrs[k]
                var dx = px[j] - xi
                var dy = py[j] - yi
                var df = vals[j] - fi
                var w = 1.0 / (dx * dx + dy * dy + 1e-12)
                basis[0] = dx
                basis[1] = dy
                basis[2] = dx * dx
                basis[3] = dx * dy
                basis[4] = dy * dy
                for r in range(5):
                    b5[r] += w * basis[r] * df
                    for c in range(5):
                        a5[r * 5 + c] += w * basis[r] * basis[c]
            if _solve_small_linear(a5, b5, 5):
                gx[i] = b5[0]
                gy[i] = b5[1]
                solved = True

        # Fallback: 2-parameter weighted linear fit.
        if not solved and len(nbrs) >= 2:
            var a2 = List[Float64](length=4, fill=0.0)
            var b2 = List[Float64](length=2, fill=0.0)
            for k in range(len(nbrs)):
                var j = nbrs[k]
                var dx = px[j] - xi
                var dy = py[j] - yi
                var df = vals[j] - fi
                var w = 1.0 / (dx * dx + dy * dy + 1e-12)
                a2[0] += w * dx * dx
                a2[1] += w * dx * dy
                a2[2] += w * dx * dy
                a2[3] += w * dy * dy
                b2[0] += w * dx * df
                b2[1] += w * dy * df
            if _solve_small_linear(a2, b2, 2):
                gx[i] = b2[0]
                gy[i] = b2[1]

    return (gx^, gy^)


def _eval_clough_tocher_triangle(
    x0: Float64,
    y0: Float64,
    f0: Float64,
    gx0: Float64,
    gy0: Float64,
    x1: Float64,
    y1: Float64,
    f1: Float64,
    gx1: Float64,
    gy1: Float64,
    x2: Float64,
    y2: Float64,
    f2: Float64,
    gx2: Float64,
    gy2: Float64,
    l0: Float64,
    l1: Float64,
    l2: Float64,
) -> Float64:
    """Evaluate the C^1 Clough-Tocher 3-subtriangle cubic macro-element at
    macro-barycentric coordinates `(l0, l1, l2)`."""
    var cx = (x0 + x1 + x2) / 3.0
    var cy = (y0 + y1 + y2) / 3.0

    # Spoke ordinates r_i = f_i + (1/3) g_i . (c - v_i).
    var r0 = f0 + (gx0 * (cx - x0) + gy0 * (cy - y0)) / 3.0
    var r1 = f1 + (gx1 * (cx - x1) + gy1 * (cy - y1)) / 3.0
    var r2 = f2 + (gx2 * (cx - x2) + gy2 * (cy - y2)) / 3.0

    # Helper to compute exterior edge ordinates and interior q_k = p_111 for
    # subtriangle T_k = (c, v_j, v_m).
    def _sub_q(
        xj: Float64,
        yj: Float64,
        fj: Float64,
        gxj: Float64,
        gyj: Float64,
        rj: Float64,
        xm: Float64,
        ym: Float64,
        fm: Float64,
        gxm: Float64,
        gym: Float64,
        rm: Float64,
        cx: Float64,
        cy: Float64,
    ) -> Tuple[Float64, Float64, Float64]:
        var ex = xm - xj
        var ey = ym - yj
        var p021 = fj + (gxj * ex + gyj * ey) / 3.0
        var p012 = fm - (gxm * ex + gym * ey) / 3.0
        var mx = 0.5 * (xj + xm)
        var my = 0.5 * (yj + ym)
        var dx = cx - mx
        var dy = cy - my
        var ee = ex * ex + ey * ey
        var alpha = (dx * ex + dy * ey) / ee if ee > 1e-30 else 0.0
        var nx = dx - alpha * ex
        var ny = dy - alpha * ey
        var d_edge = 1.5 * (fm - fj) - 0.25 * (
            (gxj + gxm) * ex + (gyj + gym) * ey
        )
        var d_mid = alpha * d_edge + 0.5 * ((gxj + gxm) * nx + (gyj + gym) * ny)
        var q = (
            (2.0 / 3.0) * d_mid
            + 0.25 * (fj + 3.0 * p021 + 3.0 * p012 + fm)
            - 0.5 * (rj + rm)
        )
        return (p021, p012, q)

    var sub0 = _sub_q(
        x1, y1, f1, gx1, gy1, r1, x2, y2, f2, gx2, gy2, r2, cx, cy
    )
    var sub1 = _sub_q(
        x2, y2, f2, gx2, gy2, r2, x0, y0, f0, gx0, gy0, r0, cx, cy
    )
    var sub2 = _sub_q(
        x0, y0, f0, gx0, gy0, r0, x1, y1, f1, gx1, gy1, r1, cx, cy
    )
    var q0 = sub0[2]
    var q1 = sub1[2]
    var q2 = sub2[2]

    # Centroid-adjacent C^1 ordinates and centroid ordinate.
    var s0 = (r0 + q1 + q2) / 3.0
    var s1 = (r1 + q2 + q0) / 3.0
    var s2 = (r2 + q0 + q1) / 3.0
    var p300 = (s0 + s1 + s2) / 3.0

    # Select subtriangle T_k where l_k = min(l0, l1, l2).
    var uc: Float64
    var uj: Float64
    var um: Float64
    var p210: Float64
    var p201: Float64
    var p120: Float64
    var p111: Float64
    var p102: Float64
    var p030: Float64
    var p021: Float64
    var p012: Float64
    var p003: Float64
    if l0 <= l1 and l0 <= l2:
        uc = 3.0 * l0
        uj = l1 - l0
        um = l2 - l0
        p210 = s1
        p201 = s2
        p120 = r1
        p111 = q0
        p102 = r2
        p030 = f1
        p021 = sub0[0]
        p012 = sub0[1]
        p003 = f2
    elif l1 <= l2:
        uc = 3.0 * l1
        uj = l2 - l1
        um = l0 - l1
        p210 = s2
        p201 = s0
        p120 = r2
        p111 = q1
        p102 = r0
        p030 = f2
        p021 = sub1[0]
        p012 = sub1[1]
        p003 = f0
    else:
        uc = 3.0 * l2
        uj = l0 - l2
        um = l1 - l2
        p210 = s0
        p201 = s1
        p120 = r0
        p111 = q2
        p102 = r1
        p030 = f0
        p021 = sub2[0]
        p012 = sub2[1]
        p003 = f1

    # Evaluate cubic Bernstein polynomial on (uc, uj, um).
    return (
        p300 * uc * uc * uc
        + 3.0 * p210 * uc * uc * uj
        + 3.0 * p201 * uc * uc * um
        + 3.0 * p120 * uc * uj * uj
        + 6.0 * p111 * uc * uj * um
        + 3.0 * p102 * uc * um * um
        + p030 * uj * uj * uj
        + 3.0 * p021 * uj * uj * um
        + 3.0 * p012 * uj * um * um
        + p003 * um * um * um
    )


struct CloughTocher2DInterpolator[dtype: DType](Movable):
    """Piecewise cubic, C^1 smooth 2D interpolator over a Delaunay
    triangulation using the Hsieh-Clough-Tocher macro-element.
    `scipy.interpolate.CloughTocher2DInterpolator(points, values)`."""

    var tri: Delaunay[Self.dtype]
    var px: List[Float64]
    var py: List[Float64]
    var values: List[Float64]
    var gx: List[Float64]
    var gy: List[Float64]
    var fill_value: Float64

    def __init__[
        P: TensorLike, V: TensorLike
    ](
        out self,
        points: P,
        values: V,
        fill_value: Float64 = _nan[DType.float64](),
    ) raises where (
        P.dtype == Self.dtype
        and V.dtype == Self.dtype
        and P.LayoutType.rank == 2
        and V.LayoutType.rank == 1
        and Self.dtype.is_floating_point()
    ):
        """Triangulate 2D `points` and estimate vertex gradients.

        Args:
            points: `n x 2` sample coordinates.
            values: `n` sample values.
            fill_value: Value returned outside the convex hull (default `nan`).

        Raises:
            If `points` is not 2D, lengths mismatch, or triangulation fails.
        """
        if points.dim_at(1) != 2:
            raise Error(
                "CloughTocher2DInterpolator: requires 2D points, got ",
                points.dim_at(1),
                "D",
            )
        var n = points.dim_at(0)
        if values.size() != n:
            raise Error(
                "CloughTocher2DInterpolator: ",
                n,
                " sites for ",
                values.size(),
                " values",
            )
        self.tri = Delaunay[Self.dtype](points)
        var ph = points.to_host()
        var vh = values.to_host()
        self.px = List[Float64](capacity=n)
        self.py = List[Float64](capacity=n)
        self.values = List[Float64](capacity=n)
        for i in range(n):
            self.px.append(Float64(ph[2 * i]))
            self.py.append(Float64(ph[2 * i + 1]))
            self.values.append(Float64(vh[i]))
        var sh = self.tri.simplices.to_host()
        var nsimp = self.tri.nsimplices
        var grads = _estimate_gradients_2d(
            self.px, self.py, self.values, sh, nsimp
        )
        self.gx = grads[0].copy()
        self.gy = grads[1].copy()
        self.fill_value = fill_value

    def __call__[
        Q: TensorLike
    ](self, xi: Q) raises -> Dynamic[Self.dtype, 1] where (
        Q.dtype == Self.dtype
        and Q.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """Evaluate the C^1 Clough-Tocher interpolant at the rows of `xi`."""
        if xi.dim_at(1) != 2:
            raise Error(
                "CloughTocher2DInterpolator: xi must have 2 columns, got ",
                xi.dim_at(1),
            )
        var m = xi.dim_at(0)
        var xh = xi.to_host()
        var sh = self.tri.simplices.to_host()
        var out_h = List[Scalar[Self.dtype]](capacity=m)
        for i in range(m):
            var loc = self.tri.locate_point(
                Float64(xh[2 * i]), Float64(xh[2 * i + 1])
            )
            var sidx = loc[0]
            if sidx < 0:
                out_h.append(Scalar[Self.dtype](self.fill_value))
            else:
                var v0 = Int(sh[3 * sidx])
                var v1 = Int(sh[3 * sidx + 1])
                var v2 = Int(sh[3 * sidx + 2])
                var val = _eval_clough_tocher_triangle(
                    self.px[v0],
                    self.py[v0],
                    self.values[v0],
                    self.gx[v0],
                    self.gy[v0],
                    self.px[v1],
                    self.py[v1],
                    self.values[v1],
                    self.gx[v1],
                    self.gy[v1],
                    self.px[v2],
                    self.py[v2],
                    self.values[v2],
                    self.gx[v2],
                    self.gy[v2],
                    loc[1],
                    loc[2],
                    loc[3],
                )
                out_h.append(Scalar[Self.dtype](val))
        return asarray(out_h^, self.tri.points.context())
