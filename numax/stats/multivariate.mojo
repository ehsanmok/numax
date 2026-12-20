"""The multivariate normal distribution over `numax.core.tensor.Tensor`:
`multivariate_normal.pdf`, `logpdf`, `rvs` and `entropy`,
`scipy.stats.multivariate_normal`'s.

**Tier 2**, through `numax.linalg`: the density of each row of `x` is
`-(d ln 2pi + ln det C + |L^-1 (x - mean)|^2) / 2` with `L` the Cholesky
factor of the covariance, so one factorization, one triangular solve
against all the centered rows at once, and one launch folding each
row's squares -- device-resident at `gpu=True`, the covariance's
diagonal read back to form the log-determinant (it is `d` numbers, the
parameter's size).

## The MAX gate

Nothing to delegate for the density itself; the factorization and the
solve are `numax.linalg`'s, which are MAX's `matmul` underneath.
"""

from std.math import (
    exp as _std_exp,
    lgamma as _std_lgamma,
    log as _std_log,
    sqrt as _std_sqrt,
)

from layout import Coord, coord_to_index_list
from layout.layout import row_major
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext

from ..core.plain import Plain
from ..core.tensorlike import TensorLike, dim, is_row_major
from ..core.tensor import Dynamic, Static, _dyn_shape
from ..core.elementwise import exp
from ..linalg.cholesky import cholesky
from ..linalg.triangular import solve_triangular
from ..special.gamma import digamma as _digamma
from .random import Generator, _standard_gamma, _word_normal
from .statistics import _target

comptime _LN_2PI = 1.8378770664093453
comptime _LN_PI = 1.1447298858494002
comptime _LN_2 = 0.6931471805599453


def _log_det_from_cholesky[
    L: TensorLike
](lower: L) raises -> Float64 where L.LayoutType.rank == 2:
    """`ln det C = 2 sum ln L_ii`, from the factor's diagonal."""
    var d = lower.dim_at(0)
    var values = lower.to_host()
    var total = 0.0
    for i in range(d):
        var diag = Float64(values[i * d + i])
        if diag <= 0:
            raise Error(
                "multivariate_normal: the covariance is not positive definite"
            )
        total += 2.0 * _std_log(diag)
    return total


struct multivariate_normal:
    """The multivariate normal distribution. `scipy.stats.multivariate_normal`.
    """

    @staticmethod
    def logpdf[
        X: TensorLike, M: TensorLike, C: TensorLike, gpu: Bool = False
    ](x: X, mean: M, cov: C) raises -> Static[X.dtype, dim[X, 0]] where (
        X.dtype.is_floating_point()
        and M.dtype == X.dtype
        and C.dtype.is_floating_point()
        and C.dtype == X.dtype
        and X.LayoutType.rank == 2
        and X.LayoutType.all_dims_known
        and M.LayoutType.rank == 1
        and M.LayoutType.all_dims_known
        and C.LayoutType.rank == 2
        and C.LayoutType.all_dims_known
        and dim[C, 1] == dim[C, 0]
        and dim[M, 0] == dim[X, 1]
        and dim[C, 0] == dim[X, 1]
    ):
        """The log density of each row of `x`.
        `scipy.stats.multivariate_normal.logpdf(x, mean, cov)`.

        Parameters:
            X: The tensor type of `x`, `(m, d)`, one point per row.
            M: The tensor type of `mean`, length `d`.
            C: The tensor type of `cov`, `(d, d)`.
            gpu: Whether to factor, solve and fold on `x`'s device.

        Args:
            x: The points.
            mean: The mean vector.
            cov: The covariance, symmetric positive definite.

        Returns:
            The `m` log densities.

        Raises:
            If `cov` is not positive definite, or a device operation fails.
        """
        comptime dtype = X.dtype
        comptime m = dim[X, 0]
        comptime d = dim[X, 1]
        var ctx = x.context()
        var lower = rebind_var[Static[dtype, d, d]](cholesky[gpu=gpu](cov))
        var log_det = _log_det_from_cholesky(lower)
        # The centered points, transposed: column `j` is `x[j] - mean`.
        var centered = Static[dtype, d, m]._uninitialized(ctx)
        var xp = x.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var mp = mean.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cp = centered.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        @always_inline
        def center[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var xp, var mp, var cp}:
            var f = coord_to_index_list(coord)[0]
            var i = f // m
            var j = f % m
            cp[unsafe_offset=f] = rebind[Scalar[dtype]](
                xp[unsafe_offset=j * d + i]
            ) - rebind[Scalar[dtype]](mp[unsafe_offset=i])

        elementwise[simd_width=1, target=_target[gpu]()](
            center, Coord(d * m), ctx
        )
        # The solve reads `centered` through its own launches; the fill
        # must have landed first.
        ctx.synchronize()
        var z = solve_triangular[gpu=gpu](lower, centered)
        ctx.synchronize()
        var out = Static[dtype, m]._uninitialized(ctx)
        var zp = z.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var op = out.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offset = Scalar[dtype](Float64(d) * _LN_2PI + log_det)

        @always_inline
        def fold[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var zp, var op, var offset}:
            var j = coord_to_index_list(coord)[0]
            var total = Scalar[dtype](0)
            for i in range(d):
                var v = rebind[Scalar[dtype]](zp[unsafe_offset=i * m + j])
                total += v * v
            op[unsafe_offset=j] = -(offset + total) / 2

        elementwise[simd_width=1, target=_target[gpu]()](fold, Coord(m), ctx)
        ctx.synchronize()
        # The kernels read these through origin-erased pointers; keep them
        # alive until the launches that read them have finished.
        _ = z^
        _ = centered^
        _ = lower^
        return out^

    @staticmethod
    def pdf[
        X: TensorLike, M: TensorLike, C: TensorLike, gpu: Bool = False
    ](x: X, mean: M, cov: C) raises -> Static[X.dtype, dim[X, 0]] where (
        X.dtype.is_floating_point()
        and M.dtype == X.dtype
        and C.dtype.is_floating_point()
        and C.dtype == X.dtype
        and X.LayoutType.rank == 2
        and X.LayoutType.all_dims_known
        and M.LayoutType.rank == 1
        and M.LayoutType.all_dims_known
        and C.LayoutType.rank == 2
        and C.LayoutType.all_dims_known
        and dim[C, 1] == dim[C, 0]
        and dim[M, 0] == dim[X, 1]
        and dim[C, 0] == dim[X, 1]
    ):
        """The density of each row of `x`, `exp(logpdf)`.
        `scipy.stats.multivariate_normal.pdf(x, mean, cov)`.

        Parameters:
            X: The tensor type of `x`, `(m, d)`, one point per row.
            M: The tensor type of `mean`, length `d`.
            C: The tensor type of `cov`, `(d, d)`.
            gpu: Whether to compute on `x`'s device.

        Args:
            x: The points.
            mean: The mean vector.
            cov: The covariance, symmetric positive definite.

        Returns:
            The `m` densities.

        Raises:
            If `cov` is not positive definite, or a device operation fails.
        """
        return exp[gpu=gpu](multivariate_normal.logpdf[gpu=gpu](x, mean, cov))

    @staticmethod
    def rvs[
        M: TensorLike, C: TensorLike, count: Int, gpu: Bool = False
    ](mean: M, cov: C, mut rng: Generator) raises -> Static[
        M.dtype, count, dim[M, 0]
    ] where (
        M.dtype.is_floating_point()
        and C.dtype == M.dtype
        and C.dtype.is_floating_point()
        and C.LayoutType.rank == 2
        and C.LayoutType.all_dims_known
        and M.LayoutType.rank == 1
        and M.LayoutType.all_dims_known
        and dim[C, 1] == dim[C, 0]
        and dim[C, 0] == dim[M, 0]
    ):
        """`count` draws, one per row. `scipy.stats.multivariate_normal.rvs`,
        through `Generator.multivariate_normal`.

        Parameters:
            M: The tensor type of `mean`, length `d`.
            C: The tensor type of `cov`, `(d, d)`.
            count: How many draws.
            gpu: Whether to draw and compute on `mean`'s device.

        Args:
            mean: The mean vector.
            cov: The covariance, symmetric positive definite.
            rng: The generator; its seed advances.

        Returns:
            A `(count, d)` tensor of draws.

        Raises:
            If `cov` is not positive definite, or a device operation fails.
        """
        return rng.multivariate_normal[count=count, gpu=gpu](mean, cov)

    @staticmethod
    def entropy[
        C: TensorLike
    ](cov: C) raises -> Float64 where (
        C.dtype.is_floating_point()
        and C.LayoutType.rank == 2
        and C.LayoutType.all_dims_known
        and dim[C, 1] == dim[C, 0]
    ):
        """The differential entropy `(d (1 + ln 2pi) + ln det C) / 2`, in
        nats. `scipy.stats.multivariate_normal.entropy`.

        Parameters:
            C: The tensor type of `cov`, `(d, d)`.

        Args:
            cov: The covariance, symmetric positive definite.

        Returns:
            The entropy.

        Raises:
            If `cov` is not positive definite.
        """
        comptime d = dim[C, 0]
        var log_det = _log_det_from_cholesky(cholesky(cov))
        return (Float64(d) * (1.0 + _LN_2PI) + log_det) / 2.0


def _chol_host(a: List[Float64], d: Int) raises -> List[Float64]:
    """Lower-triangular Cholesky factor `L` (`A = L L^T`) of a host `d x d`
    SPD matrix."""
    var L = List[Float64](length=d * d, fill=0.0)
    for j in range(d):
        var s = a[j * d + j]
        for k in range(j):
            s -= L[j * d + k] * L[j * d + k]
        if s <= 0.0:
            raise Error("multivariate: matrix is not positive definite")
        var ljj = _std_sqrt(s)
        L[j * d + j] = ljj
        for i in range(j + 1, d):
            var t = a[i * d + j]
            for k in range(j):
                t -= L[i * d + k] * L[j * d + k]
            L[i * d + j] = t / ljj
    return L^


def _solve_lower_vec(
    L: List[Float64], b: List[Float64], d: Int
) -> List[Float64]:
    """Forward substitution `L y = b`."""
    var y = List[Float64](length=d, fill=0.0)
    for i in range(d):
        var s = b[i]
        for k in range(i):
            s -= L[i * d + k] * y[k]
        y[i] = s / L[i * d + i]
    return y^


struct dirichlet:
    """The Dirichlet distribution on the `(k - 1)`-simplex.
    `scipy.stats.dirichlet`."""

    @staticmethod
    def logpdf[
        X: TensorLike, A: TensorLike
    ](x: X, alpha: A) raises -> Float64 where (
        X.dtype.is_floating_point()
        and A.dtype.is_floating_point()
        and X.LayoutType.rank == 1
        and A.LayoutType.rank == 1
    ):
        """Log probability density at simplex point `x` with concentration
        vector `alpha`. `scipy.stats.dirichlet.logpdf(x, alpha)`."""
        var k = alpha.size()
        if k < 2 or x.size() != k:
            raise Error(
                "dirichlet.logpdf: x and alpha must have equal length >= 2"
            )
        var xh = x.to_host()
        var ah = alpha.to_host()
        var sum_a = 0.0
        var sum_lg = 0.0
        var sum_x = 0.0
        var dot = 0.0
        for i in range(k):
            var ai = Float64(ah[i])
            var xi = Float64(xh[i])
            if ai <= 0.0:
                raise Error("dirichlet.logpdf: alpha entries must be positive")
            if xi <= 0.0 or xi >= 1.0:
                raise Error("dirichlet.logpdf: x entries must lie in (0, 1)")
            sum_a += ai
            sum_lg += _std_lgamma(ai)
            sum_x += xi
            dot += (ai - 1.0) * _std_log(xi)
        if abs(sum_x - 1.0) > 1e-6:
            raise Error("dirichlet.logpdf: x must sum to 1")
        return _std_lgamma(sum_a) - sum_lg + dot

    @staticmethod
    def pdf[
        X: TensorLike, A: TensorLike
    ](x: X, alpha: A) raises -> Float64 where (
        X.dtype.is_floating_point()
        and A.dtype.is_floating_point()
        and X.LayoutType.rank == 1
        and A.LayoutType.rank == 1
    ):
        """Probability density `exp(logpdf(x, alpha))`."""
        return _std_exp(dirichlet.logpdf(x, alpha))

    @staticmethod
    def rvs[
        A: TensorLike
    ](alpha: A, count: Int, mut rng: Generator) raises -> Dynamic[
        A.dtype, 2
    ] where (A.dtype.is_floating_point() and A.LayoutType.rank == 1):
        """Draw `count` independent samples from `Dirichlet(alpha)` via
        normalized Gamma draws (`(count, k)`)."""
        comptime dtype = A.dtype
        var k = alpha.size()
        if k < 2 or count < 1:
            raise Error(
                "dirichlet.rvs: requires len(alpha) >= 2 and count >= 1"
            )
        var ah = alpha.to_host()
        var alphas = List[Float64](capacity=k)
        for j in range(k):
            var aj = Float64(ah[j])
            if aj <= 0.0:
                raise Error("dirichlet.rvs: alpha entries must be positive")
            alphas.append(aj)

        var out_vals = List[Scalar[dtype]](capacity=count * k)
        for _ in range(count):
            var row = List[Float64](capacity=k)
            var s = 0.0
            for j in range(k):
                var g = _standard_gamma[DType.float64](
                    rng._advance(), 0, alphas[j]
                )
                row.append(g)
                s += g
            var inv_s = 1.0 / max(s, 1e-300)
            for j in range(k):
                out_vals.append(Scalar[dtype](row[j] * inv_s))

        var out = Dynamic[dtype, 2](
            row_major(_dyn_shape[2](count, k)), alpha.context()
        )
        out.copy_from_host(out_vals^)
        return out^

    @staticmethod
    def mean[
        A: TensorLike
    ](alpha: A) raises -> Dynamic[DType.float64, 1] where (
        A.dtype.is_floating_point() and A.LayoutType.rank == 1
    ):
        """Mean vector `alpha / sum(alpha)`."""
        var k = alpha.size()
        var ah = alpha.to_host()
        var s = 0.0
        for i in range(k):
            var ai = Float64(ah[i])
            if ai <= 0.0:
                raise Error("dirichlet.mean: alpha entries must be positive")
            s += ai
        var res = List[Float64](capacity=k)
        for i in range(k):
            res.append(Float64(ah[i]) / s)
        var out = Dynamic[DType.float64, 1](
            row_major(_dyn_shape[1](k)), alpha.context()
        )
        out.copy_from_host(res^)
        return out^

    @staticmethod
    def var[
        A: TensorLike
    ](alpha: A) raises -> Dynamic[DType.float64, 1] where (
        A.dtype.is_floating_point() and A.LayoutType.rank == 1
    ):
        """Marginal variances `a_i (a_0 - a_i) / (a_0^2 (a_0 + 1))`."""
        var k = alpha.size()
        var ah = alpha.to_host()
        var a0 = 0.0
        for i in range(k):
            var ai = Float64(ah[i])
            if ai <= 0.0:
                raise Error("dirichlet.var: alpha entries must be positive")
            a0 += ai
        var denom = a0 * a0 * (a0 + 1.0)
        var res = List[Float64](capacity=k)
        for i in range(k):
            var ai = Float64(ah[i])
            res.append(ai * (a0 - ai) / denom)
        var out = Dynamic[DType.float64, 1](
            row_major(_dyn_shape[1](k)), alpha.context()
        )
        out.copy_from_host(res^)
        return out^

    @staticmethod
    def entropy[
        A: TensorLike
    ](alpha: A) raises -> Float64 where (
        A.dtype.is_floating_point() and A.LayoutType.rank == 1
    ):
        """Differential entropy of `Dirichlet(alpha)` in nats.
        `scipy.stats.dirichlet.entropy(alpha)`."""
        var k = alpha.size()
        var ah = alpha.to_host()
        var a0 = 0.0
        var sum_lg = 0.0
        for i in range(k):
            var ai = Float64(ah[i])
            if ai <= 0.0:
                raise Error("dirichlet.entropy: alpha entries must be positive")
            a0 += ai
            sum_lg += _std_lgamma(ai)
        var log_b = sum_lg - _std_lgamma(a0)
        var psi_a0 = Float64(_digamma(Plain[DType.float64](a0)).v)
        var term = 0.0
        for i in range(k):
            var ai = Float64(ah[i])
            var psi_ai = Float64(_digamma(Plain[DType.float64](ai)).v)
            term += (ai - 1.0) * psi_ai
        return log_b + (a0 - Float64(k)) * psi_a0 - term


def _multivariate_lgamma(a: Float64, p: Int) -> Float64:
    """Log multivariate gamma `ln Gamma_p(a)`."""
    var total = 0.25 * Float64(p * (p - 1)) * _LN_PI
    for j in range(p):
        total += _std_lgamma(a - 0.5 * Float64(j))
    return total


struct wishart:
    """The Wishart distribution over `p x p` symmetric positive definite
    matrices. `scipy.stats.wishart`."""

    @staticmethod
    def logpdf[
        X: TensorLike, S: TensorLike
    ](x: X, df: Float64, scale: S) raises -> Float64 where (
        X.dtype.is_floating_point()
        and S.dtype.is_floating_point()
        and X.LayoutType.rank == 2
        and S.LayoutType.rank == 2
    ):
        """Log probability density of `W_p(df, scale)` at SPD matrix `x`.
        `scipy.stats.wishart.logpdf(x, df, scale)`."""
        var p = scale.dim_at(0)
        if (
            scale.dim_at(1) != p
            or x.dim_at(0) != p
            or x.dim_at(1) != p
            or p < 1
        ):
            raise Error(
                "wishart.logpdf: x and scale must be matching square matrices"
            )
        if df <= Float64(p - 1):
            raise Error("wishart.logpdf: df must exceed p - 1")

        var xh = x.to_host()
        var sh = scale.to_host()
        var x_mat = List[Float64](capacity=p * p)
        var s_mat = List[Float64](capacity=p * p)
        for i in range(p * p):
            x_mat.append(Float64(xh[i]))
            s_mat.append(Float64(sh[i]))

        var Lx = _chol_host(x_mat, p)
        var Ls = _chol_host(s_mat, p)
        var log_det_x = 0.0
        var log_det_s = 0.0
        for i in range(p):
            log_det_x += 2.0 * _std_log(Lx[i * p + i])
            log_det_s += 2.0 * _std_log(Ls[i * p + i])

        # tr(scale^{-1} x) = ||Ls^{-1} Lx||_F^2.
        var trace_term = 0.0
        for col in range(p):
            var rhs = List[Float64](capacity=p)
            for row in range(p):
                rhs.append(Lx[row * p + col])
            var sol = _solve_lower_vec(Ls, rhs, p)
            for row in range(p):
                trace_term += sol[row] * sol[row]

        var log_norm = (
            0.5 * df * Float64(p) * _LN_2
            + 0.5 * df * log_det_s
            + _multivariate_lgamma(0.5 * df, p)
        )
        return (
            0.5 * (df - Float64(p) - 1.0) * log_det_x
            - 0.5 * trace_term
            - log_norm
        )

    @staticmethod
    def pdf[
        X: TensorLike, S: TensorLike
    ](x: X, df: Float64, scale: S) raises -> Float64 where (
        X.dtype.is_floating_point()
        and S.dtype.is_floating_point()
        and X.LayoutType.rank == 2
        and S.LayoutType.rank == 2
    ):
        """Probability density `exp(logpdf(x, df, scale))`."""
        return _std_exp(wishart.logpdf(x, df, scale))

    @staticmethod
    def rvs[
        S: TensorLike
    ](df: Float64, scale: S, mut rng: Generator) raises -> Dynamic[
        S.dtype, 2
    ] where (S.dtype.is_floating_point() and S.LayoutType.rank == 2):
        """Draw one `p x p` SPD sample from `W_p(df, scale)` via Bartlett's
        decomposition (`W = L A A^T L^T`). `scipy.stats.wishart.rvs`."""
        comptime dtype = S.dtype
        var p = scale.dim_at(0)
        if scale.dim_at(1) != p or p < 1:
            raise Error("wishart.rvs: scale must be square")
        if df <= Float64(p - 1):
            raise Error("wishart.rvs: df must exceed p - 1")

        var sh = scale.to_host()
        var s_mat = List[Float64](capacity=p * p)
        for i in range(p * p):
            s_mat.append(Float64(sh[i]))
        var L = _chol_host(s_mat, p)

        # Bartlett lower-triangular matrix A:
        # A_ii = sqrt(chi2(df - i)) = sqrt(2 * Gamma((df - i) / 2, 1)),
        # A_ij ~ N(0, 1) for i > j.
        var A = List[Float64](length=p * p, fill=0.0)
        for i in range(p):
            var g = _standard_gamma[DType.float64](
                rng._advance(), 0, 0.5 * (df - Float64(i))
            )
            A[i * p + i] = _std_sqrt(2.0 * g)
            for j in range(i):
                A[i * p + j] = _word_normal[DType.float64](rng._advance(), 0)

        # B = L @ A (both lower triangular), then W = B @ B^T.
        var B = List[Float64](length=p * p, fill=0.0)
        for i in range(p):
            for j in range(i + 1):
                var s = 0.0
                for k in range(j, i + 1):
                    s += L[i * p + k] * A[k * p + j]
                B[i * p + j] = s

        var W = List[Scalar[dtype]](length=p * p, fill=Scalar[dtype](0))
        for i in range(p):
            for j in range(p):
                var s = 0.0
                var kmax = min(i, j) + 1
                for k in range(kmax):
                    s += B[i * p + k] * B[j * p + k]
                W[i * p + j] = Scalar[dtype](s)

        var out = Dynamic[dtype, 2](
            row_major(_dyn_shape[2](p, p)), scale.context()
        )
        out.copy_from_host(W^)
        return out^

    @staticmethod
    def entropy[
        S: TensorLike
    ](df: Float64, scale: S) raises -> Float64 where (
        S.dtype.is_floating_point() and S.LayoutType.rank == 2
    ):
        """Differential entropy of `W_p(df, scale)` in nats.
        `scipy.stats.wishart.entropy(df, scale)`."""
        var p = scale.dim_at(0)
        if scale.dim_at(1) != p or p < 1:
            raise Error("wishart.entropy: scale must be square")
        if df <= Float64(p - 1):
            raise Error("wishart.entropy: df must exceed p - 1")
        var sh = scale.to_host()
        var s_mat = List[Float64](capacity=p * p)
        for i in range(p * p):
            s_mat.append(Float64(sh[i]))
        var Ls = _chol_host(s_mat, p)
        var log_det_s = 0.0
        for i in range(p):
            log_det_s += 2.0 * _std_log(Ls[i * p + i])

        var mv_psi = 0.0
        for j in range(p):
            mv_psi += Float64(
                _digamma(Plain[DType.float64](0.5 * (df - Float64(j)))).v
            )
        var fp = Float64(p)
        return (
            0.5 * (fp + 1.0) * log_det_s
            + 0.5 * fp * (fp + 1.0) * _LN_2
            + _multivariate_lgamma(0.5 * df, p)
            - 0.5 * (df - fp - 1.0) * mv_psi
            + 0.5 * df * fp
        )
