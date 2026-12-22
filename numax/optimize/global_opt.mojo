"""Global and derivative-free constrained optimization:
`differential_evolution` (host and GPU-batched), `dual_annealing`, and `cobyla`.

**This module is tier 2**: iterative drivers that converge to tolerances.
`differential_evolution_batched` launches the entire population evaluation of
every generation in a single CPU or GPU `elementwise` kernel, so expensive
black-box objectives evaluate all candidates in parallel on the accelerator.

## The MAX gate

MAX has no global or derivative-free optimization algorithms; the batched
population evaluator delegates execution to `numax.core._drive.elementwise`.
**Extend.**
"""

from numax.core._repr import write_struct
from layout import Coord, coord_to_index_list
from layout.layout import row_major
from max.gpu.host import DeviceContext
from std.collections import Array
from std.math import (
    cos as _cos,
    exp as _exp,
    log as _log,
    pi as _pi,
    sin as _sin,
    sqrt as _sqrt,
    tan as _tan,
)

from ..core._drive import elementwise
from ..core.tensor import Dynamic, Static, _dyn_shape, _same_order, asarray


def _target[gpu: Bool]() -> StaticString:
    comptime if gpu:
        return "gpu"
    else:
        return "cpu"


# Deterministic splitmix64 / xoshiro-style PRNG for reproducible global search.
struct _Rng(Copyable, Movable):
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed if seed != 0 else UInt64(0x9E3779B97F4A7C15)

    def next_u64(mut self) -> UInt64:
        self.state += UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    def uniform(mut self) -> Float64:
        return Float64(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def randint(mut self, hi: Int) -> Int:
        return Int(self.next_u64() % UInt64(hi))

    def normal(mut self) -> Float64:
        var u1 = max(self.uniform(), 1e-15)
        var u2 = self.uniform()
        return _sqrt(-2.0 * _log(u1)) * _cos(2.0 * _pi * u2)


struct GlobalOptResult[dtype: DType = DType.float64](Movable, Writable):
    """Result of `differential_evolution`, `dual_annealing`, or `cobyla`."""

    var x: Dynamic[Self.dtype, 1]
    var f_x: Float64
    var nit: Int
    var nfev: Int
    var converged: Bool
    var message: String

    def __init__(
        out self,
        var x: Dynamic[Self.dtype, 1],
        f_x: Float64,
        nit: Int,
        nfev: Int,
        converged: Bool,
        message: String,
    ):
        self.x = x^
        self.f_x = f_x
        self.nit = nit
        self.nfev = nfev
        self.converged = converged
        self.message = message

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


# ------------------------------------------------ Differential Evolution (host)


def differential_evolution[
    f: def(List[Float64]) thin -> Float64
](
    lower: List[Float64],
    upper: List[Float64],
    popsize: Int = 15,
    maxiter: Int = 500,
    mutation: Float64 = 0.7,
    recombination: Float64 = 0.8,
    tol: Float64 = 1e-6,
    seed: Int = 42,
) raises -> GlobalOptResult[DType.float64]:
    """Global minimization over box bounds via Differential Evolution
    (`best1bin` strategy with Latin-hypercube initialization).
    `scipy.optimize.differential_evolution`.

    Parameters:
        f: Objective function mapping a `List[Float64]` of length `d` to a
            scalar cost.

    Args:
        lower: Lower box bounds (`len == d`).
        upper: Upper box bounds (`len == d`).
        popsize: Population multiplier (`N = max(popsize * d, 4)`).
        maxiter: Maximum number of generations.
        mutation: Differential weight `F` (dithered in `[0.5 * F, 1.0]`).
        recombination: Crossover probability `CR in [0, 1]`.
        tol: Population convergence tolerance on objective standard deviation.
        seed: PRNG seed for reproducibility.

    Returns:
        A `GlobalOptResult` with best vector `x`, value `f_x`, iteration and
        evaluation counts.

    Raises:
        If bounds are empty or invalid (`lower[i] >= upper[i]`).
    """
    var d = len(lower)
    if d == 0 or len(upper) != d:
        raise Error(
            "differential_evolution: lower and upper must have same non-zero"
            " length"
        )
    for j in range(d):
        if lower[j] >= upper[j]:
            raise Error(
                "differential_evolution: lower[", j, "] >= upper[", j, "]"
            )

    var npop = max(popsize * d, 6)
    var rng = _Rng(UInt64(seed))

    # Stratified Latin-hypercube initialization.
    var pop = List[Float64](length=npop * d, fill=0.0)
    for j in range(d):
        var perm = List[Int](capacity=npop)
        for i in range(npop):
            perm.append(i)
        for i in range(npop - 1, 0, -1):
            var k = rng.randint(i + 1)
            var tmp = perm[i]
            perm[i] = perm[k]
            perm[k] = tmp
        var span = upper[j] - lower[j]
        for i in range(npop):
            var u = (Float64(perm[i]) + rng.uniform()) / Float64(npop)
            pop[i * d + j] = lower[j] + u * span

    var vals = List[Float64](length=npop, fill=0.0)
    var best_idx = 0
    var best_val = Float64.max
    var cand = List[Float64](length=d, fill=0.0)
    for i in range(npop):
        for j in range(d):
            cand[j] = pop[i * d + j]
        var fv = f(cand)
        vals[i] = fv
        if fv < best_val:
            best_val = fv
            best_idx = i
    var nfev = npop
    var converged = False
    var nit = 0

    for gen in range(maxiter):
        nit = gen + 1
        var f_weight = (0.5 + 0.5 * rng.uniform()) * mutation
        for i in range(npop):
            # Pick 2 distinct random indices different from i and best_idx.
            var r1 = rng.randint(npop)
            while r1 == i:
                r1 = rng.randint(npop)
            var r2 = rng.randint(npop)
            while r2 == i or r2 == r1:
                r2 = rng.randint(npop)
            var j_rand = rng.randint(d)
            for j in range(d):
                if rng.uniform() < recombination or j == j_rand:
                    var v = pop[best_idx * d + j] + f_weight * (
                        pop[r1 * d + j] - pop[r2 * d + j]
                    )
                    if v < lower[j]:
                        v = (
                            lower[j]
                            + rng.uniform() * (upper[j] - lower[j]) * 0.1
                        )
                    elif v > upper[j]:
                        v = (
                            upper[j]
                            - rng.uniform() * (upper[j] - lower[j]) * 0.1
                        )
                    cand[j] = v
                else:
                    cand[j] = pop[i * d + j]
            var fv = f(cand)
            nfev += 1
            if fv <= vals[i]:
                vals[i] = fv
                for j in range(d):
                    pop[i * d + j] = cand[j]
                if fv < best_val:
                    best_val = fv
                    best_idx = i

        # Check population objective spread for convergence.
        var mean_v = 0.0
        for i in range(npop):
            mean_v += vals[i]
        mean_v /= Float64(npop)
        var var_v = 0.0
        for i in range(npop):
            var dv = vals[i] - mean_v
            var_v += dv * dv
        var std_v = _sqrt(var_v / Float64(npop))
        if std_v <= tol * (abs(mean_v) + 1.0):
            converged = True
            break

    var best_x = List[Float64](capacity=d)
    for j in range(d):
        best_x.append(pop[best_idx * d + j])
    return GlobalOptResult[DType.float64](
        asarray(best_x^, DeviceContext.cpu()),
        best_val,
        nit,
        nfev,
        converged,
        "converged" if converged else "maxiter reached",
    )


# ------------------------------------ GPU-Batched Differential Evolution


def differential_evolution_batched[
    n_vars: Int,
    eval_cand: def[dtype: DType](Array[Scalar[dtype], n_vars]) thin -> Scalar[
        dtype
    ],
    dtype: DType = DType.float32,
    gpu: Bool = False,
](
    lower: Array[Scalar[dtype], n_vars],
    upper: Array[Scalar[dtype], n_vars],
    popsize: Int = 32,
    maxiter: Int = 300,
    mutation: Float64 = 0.7,
    recombination: Float64 = 0.8,
    tol: Float64 = 1e-5,
    seed: Int = 42,
) raises -> GlobalOptResult[dtype] where dtype.is_floating_point():
    """GPU- or CPU-batched Differential Evolution: evaluates the ENTIRE trial
    population of every generation in ONE parallel `elementwise` launch on the
    target device!

    Parameters:
        n_vars: Problem dimension.
        eval_cand: Device-launchable objective evaluating a single candidate
            `Array[Scalar[dtype], n_vars] -> Scalar[dtype]`.
        dtype: Element precision (`float32` recommended on Metal/CUDA).
        gpu: Run population evaluations on the GPU when `True`.

    Args:
        lower: Lower box bounds.
        upper: Upper box bounds.
        popsize: Total population size (`max(popsize, 8)`).
        maxiter: Maximum generations.
        mutation: Differential weight `F`.
        recombination: Crossover probability `CR`.
        tol: Population objective standard-deviation tolerance.
        seed: PRNG seed.
        ctx: Optional `DeviceContext` (defaults to GPU if `gpu=True`, else CPU).

    Returns:
        A `GlobalOptResult[dtype]` on the target device.

    Raises:
        If bounds are invalid or a device launch fails.
    """
    for j in range(n_vars):
        if lower[j] >= upper[j]:
            raise Error(
                "differential_evolution_batched: lower[",
                j,
                "] >= upper[",
                j,
                "]",
            )
    var npop = max(popsize, 8)
    var dev: DeviceContext.Unknown
    comptime if gpu:
        dev = rebind_var[DeviceContext.Unknown](DeviceContext())
    else:
        dev = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())

    var rng = _Rng(UInt64(seed))
    var pop_h = List[Scalar[dtype]](length=npop * n_vars, fill=Scalar[dtype](0))
    for i in range(npop):
        for j in range(n_vars):
            var u = rng.uniform()
            pop_h[i * n_vars + j] = Scalar[dtype](
                Float64(lower[j]) + u * (Float64(upper[j]) - Float64(lower[j]))
            )

    var trials_h = List[Scalar[dtype]](
        length=npop * n_vars, fill=Scalar[dtype](0)
    )
    var trials_dev = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](npop, n_vars)), dev
    )
    var scores_dev = Dynamic[dtype, 1](row_major(_dyn_shape[1](npop)), dev)

    def _eval_batch(
        host_mat: List[Scalar[dtype]],
        mut td: Dynamic[dtype, 2],
        mut sd: Dynamic[dtype, 1],
        d_ctx: DeviceContext.Unknown,
        pop_n: Int,
    ) raises -> List[Scalar[dtype]]:
        var buf = asarray(host_mat.copy(), d_ctx)
        var src = buf.tile()
        var dst = td.tile()
        var tot = pop_n * n_vars

        @always_inline
        def copy_in[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var src, var dst}:
            var idx = coord_to_index_list(coord)[0]
            dst.unsafe_ptr()[unsafe_offset=idx] = src.unsafe_ptr()[
                unsafe_offset=idx
            ]

        elementwise[simd_width=1, target=_target[gpu]()](
            copy_in, Coord(tot), d_ctx
        )
        var tp = td.tile()
        var sp = sd.tile()

        @always_inline
        def eval_kernel[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var tp, var sp}:
            var row = coord_to_index_list(coord)[0]
            var x = Array[Scalar[dtype], n_vars](fill=Scalar[dtype](0))
            comptime for c in range(n_vars):
                x[c] = tp.unsafe_ptr()[unsafe_offset=row * n_vars + c]
            sp.unsafe_ptr()[unsafe_offset=row] = eval_cand[dtype](x)

        elementwise[simd_width=1, target=_target[gpu]()](
            eval_kernel, Coord(pop_n), d_ctx
        )
        d_ctx.synchronize()
        _ = buf^
        return sd.to_host()

    var vals = _eval_batch(pop_h, trials_dev, scores_dev, dev, npop)
    var best_idx = 0
    var best_val = Float64(vals[0])
    for i in range(1, npop):
        if Float64(vals[i]) < best_val:
            best_val = Float64(vals[i])
            best_idx = i
    var nfev = npop
    var converged = False
    var nit = 0

    for gen in range(maxiter):
        nit = gen + 1
        var f_weight = (0.5 + 0.5 * rng.uniform()) * mutation
        for i in range(npop):
            var r1 = rng.randint(npop)
            while r1 == i:
                r1 = rng.randint(npop)
            var r2 = rng.randint(npop)
            while r2 == i or r2 == r1:
                r2 = rng.randint(npop)
            var j_rand = rng.randint(n_vars)
            for j in range(n_vars):
                if rng.uniform() < recombination or j == j_rand:
                    var v = Float64(pop_h[best_idx * n_vars + j]) + f_weight * (
                        Float64(pop_h[r1 * n_vars + j])
                        - Float64(pop_h[r2 * n_vars + j])
                    )
                    var lo = Float64(lower[j])
                    var hi = Float64(upper[j])
                    if v < lo:
                        v = lo + rng.uniform() * (hi - lo) * 0.1
                    elif v > hi:
                        v = hi - rng.uniform() * (hi - lo) * 0.1
                    trials_h[i * n_vars + j] = Scalar[dtype](v)
                else:
                    trials_h[i * n_vars + j] = pop_h[i * n_vars + j]

        var trial_vals = _eval_batch(
            trials_h, trials_dev, scores_dev, dev, npop
        )
        nfev += npop
        for i in range(npop):
            if Float64(trial_vals[i]) <= Float64(vals[i]):
                vals[i] = trial_vals[i]
                for j in range(n_vars):
                    pop_h[i * n_vars + j] = trials_h[i * n_vars + j]
                if Float64(trial_vals[i]) < best_val:
                    best_val = Float64(trial_vals[i])
                    best_idx = i

        var mean_v = 0.0
        for i in range(npop):
            mean_v += Float64(vals[i])
        mean_v /= Float64(npop)
        var var_v = 0.0
        for i in range(npop):
            var dv = Float64(vals[i]) - mean_v
            var_v += dv * dv
        if _sqrt(var_v / Float64(npop)) <= tol * (abs(mean_v) + 1.0):
            converged = True
            break

    var best_x = List[Scalar[dtype]](capacity=n_vars)
    for j in range(n_vars):
        best_x.append(pop_h[best_idx * n_vars + j])
    return GlobalOptResult[dtype](
        asarray(best_x^, dev),
        best_val,
        nit,
        nfev,
        converged,
        "converged" if converged else "maxiter reached",
    )


# ------------------------------------------------ Dual Annealing


def _local_nelder_mead_box[
    f: def(List[Float64]) thin -> Float64
](
    mut x: List[Float64],
    lower: List[Float64],
    upper: List[Float64],
    max_evals: Int,
) -> Tuple[Float64, Int]:
    """Bounded Nelder-Mead local polish around `x`."""
    var d = len(x)
    var m = d + 1
    var simplex = List[Float64](length=m * d, fill=0.0)
    var fvals = List[Float64](length=m, fill=0.0)
    var evals = 0

    def _eval_clamped(
        pt: List[Float64], lo: List[Float64], hi: List[Float64]
    ) -> Float64:
        var c = List[Float64](capacity=len(pt))
        for j in range(len(pt)):
            var v = pt[j]
            if v < lo[j]:
                v = lo[j]
            elif v > hi[j]:
                v = hi[j]
            c.append(v)
        return f(c)

    for j in range(d):
        simplex[j] = x[j]
    fvals[0] = _eval_clamped(x, lower, upper)
    evals += 1

    for i in range(d):
        var pt = x.copy()
        var step = 0.05 * (upper[i] - lower[i])
        if pt[i] + step <= upper[i]:
            pt[i] += step
        else:
            pt[i] -= step
        for j in range(d):
            simplex[(i + 1) * d + j] = pt[j]
        fvals[i + 1] = _eval_clamped(pt, lower, upper)
        evals += 1

    var centroid = List[Float64](length=d, fill=0.0)
    var trial = List[Float64](length=d, fill=0.0)

    while evals < max_evals:
        # Find best, worst, second-worst.
        var best = 0
        var worst = 0
        for i in range(1, m):
            if fvals[i] < fvals[best]:
                best = i
            if fvals[i] > fvals[worst]:
                worst = i
        var second = best
        for i in range(m):
            if i != worst and fvals[i] > fvals[second]:
                second = i

        if abs(fvals[worst] - fvals[best]) < 1e-12:
            break

        for j in range(d):
            var s = 0.0
            for i in range(m):
                if i != worst:
                    s += simplex[i * d + j]
            centroid[j] = s / Float64(d)

        # Reflection.
        for j in range(d):
            var v = 2.0 * centroid[j] - simplex[worst * d + j]
            trial[j] = min(max(v, lower[j]), upper[j])
        var fr = f(trial)
        evals += 1

        if fr < fvals[best]:
            # Expansion.
            var exp_pt = List[Float64](length=d, fill=0.0)
            for j in range(d):
                var v = centroid[j] + 2.0 * (trial[j] - centroid[j])
                exp_pt[j] = min(max(v, lower[j]), upper[j])
            var fe = f(exp_pt)
            evals += 1
            if fe < fr:
                for j in range(d):
                    simplex[worst * d + j] = exp_pt[j]
                fvals[worst] = fe
            else:
                for j in range(d):
                    simplex[worst * d + j] = trial[j]
                fvals[worst] = fr
        elif fr < fvals[second]:
            for j in range(d):
                simplex[worst * d + j] = trial[j]
            fvals[worst] = fr
        else:
            # Contraction.
            for j in range(d):
                var v = centroid[j] + 0.5 * (
                    simplex[worst * d + j] - centroid[j]
                )
                trial[j] = min(max(v, lower[j]), upper[j])
            var fc = f(trial)
            evals += 1
            if fc < fvals[worst]:
                for j in range(d):
                    simplex[worst * d + j] = trial[j]
                fvals[worst] = fc
            else:
                # Shrink toward best.
                for i in range(m):
                    if i == best:
                        continue
                    for j in range(d):
                        var v = simplex[best * d + j] + 0.5 * (
                            simplex[i * d + j] - simplex[best * d + j]
                        )
                        simplex[i * d + j] = min(max(v, lower[j]), upper[j])
                        trial[j] = simplex[i * d + j]
                    fvals[i] = f(trial)
                    evals += 1

    var best = 0
    for i in range(1, m):
        if fvals[i] < fvals[best]:
            best = i
    for j in range(d):
        x[j] = simplex[best * d + j]
    return (fvals[best], evals)


def dual_annealing[
    f: def(List[Float64]) thin -> Float64
](
    lower: List[Float64],
    upper: List[Float64],
    maxiter: Int = 500,
    initial_temp: Float64 = 5230.0,
    visit: Float64 = 2.62,
    accept: Float64 = -5.0,
    seed: Int = 42,
) raises -> GlobalOptResult[DType.float64]:
    """Global optimization via Generalized Simulated Annealing + local Nelder-Mead
    search (Tsallis visiting & acceptance distributions).
    `scipy.optimize.dual_annealing`.

    Parameters:
        f: Objective function mapping a `List[Float64]` of length `d` to a
            scalar cost.

    Args:
        lower: Lower box bounds.
        upper: Upper box bounds.
        maxiter: Number of annealing temperature steps.
        initial_temp: Initial temperature `T_0`.
        visit: Visiting distribution parameter `q_v in (1, 3)` (default 2.62).
        accept: Acceptance parameter `q_a < 0` (default -5.0).
        seed: PRNG seed.

    Returns:
        A `GlobalOptResult` with best vector `x`, value `f_x`, iteration and
        evaluation counts.

    Raises:
        If bounds are empty or invalid.
    """
    var d = len(lower)
    if d == 0 or len(upper) != d:
        raise Error("dual_annealing: invalid bounds")
    for j in range(d):
        if lower[j] >= upper[j]:
            raise Error("dual_annealing: lower[", j, "] >= upper[", j, "]")

    var rng = _Rng(UInt64(seed))
    var cur = List[Float64](capacity=d)
    for j in range(d):
        cur.append(lower[j] + rng.uniform() * (upper[j] - lower[j]))
    var f_cur = f(cur)
    var best = cur.copy()
    var f_best = f_cur
    var nfev = 1

    var qv1 = visit - 1.0
    var t1 = _exp(qv1 * _log(2.0)) - 1.0

    for step in range(1, maxiter + 1):
        var t = (
            initial_temp * t1 / (_exp(qv1 * _log(Float64(step) + 1.0)) - 1.0)
        )
        var temp_scale = _sqrt(t / initial_temp)

        # SciPy Dual Annealing performs full-vector + per-coordinate visiting
        # trials per temperature step (`2 * d` trials).
        for sub in range(2 * d):
            var cand = cur.copy()
            if sub < d:
                # Full-vector visiting jump.
                for j in range(d):
                    var span = upper[j] - lower[j]
                    var u = rng.uniform() - 0.5
                    var cauchy = min(max(_tan(_pi * u), -20.0), 20.0)
                    var jump = cauchy * temp_scale * span * 0.25
                    var v = cur[j] + jump
                    var w = (v - lower[j]) / span
                    w = w - Float64(Int(w))
                    if w < 0.0:
                        w += 1.0
                    cand[j] = lower[j] + w * span
            else:
                # Single-coordinate jump on coordinate `j = sub - d`.
                var j = sub - d
                var span = upper[j] - lower[j]
                var u = rng.uniform() - 0.5
                var cauchy = min(max(_tan(_pi * u), -20.0), 20.0)
                var jump = cauchy * temp_scale * span * 0.25
                var v = cur[j] + jump
                var w = (v - lower[j]) / span
                w = w - Float64(Int(w))
                if w < 0.0:
                    w += 1.0
                cand[j] = lower[j] + w * span

            var f_cand = f(cand)
            nfev += 1
            var accepted = False
            if f_cand < f_cur:
                accepted = True
            else:
                var pqv = 1.0 - (1.0 - accept) * (f_cand - f_cur) / max(
                    t, 1e-12
                )
                var prob = 0.0
                if pqv > 0.0:
                    prob = _exp(_log(pqv) / (1.0 - accept))
                if rng.uniform() < prob:
                    accepted = True
            if accepted:
                cur = cand.copy()
                f_cur = f_cand
                if f_cur < f_best:
                    f_best = f_cur
                    best = cur.copy()
                    var polished = cur.copy()
                    var pol = _local_nelder_mead_box[f](
                        polished, lower, upper, max(40 * d, 80)
                    )
                    nfev += pol[1]
                    if pol[0] < f_best:
                        f_best = pol[0]
                        best = polished^
        # Periodic local polish from current annealing state (escaping local basins).
        if step % 20 == 0:
            var polished = cur.copy()
            var pol = _local_nelder_mead_box[f](
                polished, lower, upper, max(40 * d, 80)
            )
            nfev += pol[1]
            if pol[0] < f_best:
                f_best = pol[0]
                best = polished^

    # Final local polish on best point.
    var pol = _local_nelder_mead_box[f](best, lower, upper, max(60 * d, 120))
    nfev += pol[1]
    if pol[0] < f_best:
        f_best = pol[0]

    return GlobalOptResult[DType.float64](
        asarray(best^, DeviceContext.cpu()),
        f_best,
        maxiter,
        nfev,
        True,
        "annealing complete",
    )


# ------------------------------------------------ COBYLA (derivative-free constrained)


def _solve_dense_small(
    mut a: List[Float64], mut b: List[Float64], n: Int
) -> Bool:
    for k in range(n):
        var piv = k
        var best = abs(a[k * n + k])
        for i in range(k + 1, n):
            var v = abs(a[i * n + k])
            if v > best:
                best = v
                piv = i
        if best < 1e-14:
            return False
        if piv != k:
            for j in range(k, n):
                var tmp = a[k * n + j]
                a[k * n + j] = a[piv * n + j]
                a[piv * n + j] = tmp
            var tb = b[k]
            b[k] = b[piv]
            b[piv] = tb
        var inv_d = 1.0 / a[k * n + k]
        for i in range(k + 1, n):
            var fac = a[i * n + k] * inv_d
            for j in range(k, n):
                a[i * n + j] -= fac * a[k * n + j]
            b[i] -= fac * b[k]
    for i in range(n - 1, -1, -1):
        var s = b[i]
        for j in range(i + 1, n):
            s -= a[i * n + j] * b[j]
        b[i] = s / a[i * n + i]
    return True


def cobyla[
    f: def(List[Float64]) thin -> Float64,
    con: def(List[Float64]) thin -> List[Float64],
](
    x0: List[Float64],
    rhobeg: Float64 = 1.0,
    rhoend: Float64 = 1e-6,
    maxfun: Int = 2000,
) raises -> GlobalOptResult[DType.float64]:
    """Derivative-free constrained optimization by linear approximations
    (Powell's COBYLA). `scipy.optimize.minimize(..., method="COBYLA")`.

    Minimizes `f(x)` subject to `con(x)[k] >= 0` for all `k` (SciPy's
    non-negative inequality convention). Fits linear models of the objective
    and every constraint on a `(d + 1)`-vertex simplex inside a shrinking
    trust region of radius `rho` (`rhobeg -> rhoend`), solving the trust-region
    subproblem via projected active-set / penalty descent on the linear model.

    Parameters:
        f: Scalar objective `f(x) -> Float64`.
        con: Constraint function `con(x) -> List[Float64]` where feasible
            points satisfy `con(x)[k] >= 0` for every `k` (return an empty
            list for unconstrained problems).

    Args:
        x0: Initial point (`len == d`).
        rhobeg: Initial trust-region radius.
        rhoend: Final trust-region radius (stopping accuracy).
        maxfun: Maximum objective/constraint evaluations.

    Returns:
        A `GlobalOptResult` with optimal `x`, `f_x`, iteration and evaluation
        counts, and convergence flag.

    Raises:
        If `x0` is empty or `rhobeg <= 0`.
    """
    var d = len(x0)
    if d == 0:
        raise Error("cobyla: x0 must be non-empty")
    if rhobeg <= 0.0:
        raise Error("cobyla: rhobeg must be positive")

    var m_vert = d + 1
    var sim = List[Float64](length=m_vert * d, fill=0.0)
    var fvals = List[Float64](length=m_vert, fill=0.0)
    var c0 = con(x0)
    var ncon = len(c0)
    var cvals = List[Float64](length=m_vert * max(ncon, 1), fill=0.0)
    var maxcv = List[Float64](length=m_vert, fill=0.0)

    def _max_viol(cv: List[Float64]) -> Float64:
        var mv = 0.0
        for k in range(len(cv)):
            if -cv[k] > mv:
                mv = -cv[k]
        return mv

    # Initialize simplex: vertex 0 = x0, vertex i+1 = x0 + rhobeg * e_i.
    for j in range(d):
        sim[j] = x0[j]
    fvals[0] = f(x0)
    for k in range(ncon):
        cvals[k] = c0[k]
    maxcv[0] = _max_viol(c0)
    var nfev = 1

    for i in range(d):
        var pt = x0.copy()
        pt[i] += rhobeg
        for j in range(d):
            sim[(i + 1) * d + j] = pt[j]
        fvals[i + 1] = f(pt)
        var ck = con(pt)
        for k in range(ncon):
            cvals[(i + 1) * max(ncon, 1) + k] = ck[k]
        maxcv[i + 1] = _max_viol(ck)
        nfev += 1

    var rho = rhobeg
    var parmu = 10.0
    var nit = 0
    var converged = False
    var nc_stride = max(ncon, 1)

    while nfev < maxfun:
        nit += 1
        # Choose best vertex under current merit phi = f + parmu * maxcv.
        var best = 0
        var best_phi = fvals[0] + parmu * maxcv[0]
        for i in range(1, m_vert):
            var phi = fvals[i] + parmu * maxcv[i]
            if phi < best_phi:
                best_phi = phi
                best = i

        # Move best vertex to slot 0.
        if best != 0:
            for j in range(d):
                var tmp = sim[j]
                sim[j] = sim[best * d + j]
                sim[best * d + j] = tmp
            var tf = fvals[0]
            fvals[0] = fvals[best]
            fvals[best] = tf
            var tm = maxcv[0]
            maxcv[0] = maxcv[best]
            maxcv[best] = tm
            for k in range(ncon):
                var tc = cvals[k]
                cvals[k] = cvals[best * nc_stride + k]
                cvals[best * nc_stride + k] = tc

        # Build edge matrix E (d x d): row i = sim[i+1] - sim[0].
        var e_mat = List[Float64](length=d * d, fill=0.0)
        var rhs_f = List[Float64](length=d, fill=0.0)
        for i in range(d):
            for j in range(d):
                e_mat[i * d + j] = sim[(i + 1) * d + j] - sim[j]
            rhs_f[i] = fvals[i + 1] - fvals[0]

        var e_copy = e_mat.copy()
        var grad_f = rhs_f.copy()
        var ok = _solve_dense_small(e_copy, grad_f, d)
        if not ok:
            # Reset simplex around vertex 0 at radius rho.
            for i in range(d):
                var pt = List[Float64](capacity=d)
                for j in range(d):
                    pt.append(sim[j] + (rho if j == i else 0.0))
                    sim[(i + 1) * d + j] = pt[j]
                fvals[i + 1] = f(pt)
                var ck = con(pt)
                for k in range(ncon):
                    cvals[(i + 1) * nc_stride + k] = ck[k]
                maxcv[i + 1] = _max_viol(ck)
                nfev += 1
            continue

        # Linear constraint gradients: c_k(x0 + step) ~= c0_k + grad_c[k] . step.
        var grad_c = List[Float64](length=ncon * d, fill=0.0)
        for k in range(ncon):
            var ec = e_mat.copy()
            var rc = List[Float64](length=d, fill=0.0)
            for i in range(d):
                rc[i] = cvals[(i + 1) * nc_stride + k] - cvals[k]
            if _solve_dense_small(ec, rc, d):
                for j in range(d):
                    grad_c[k * d + j] = rc[j]

        # Compute trust-region step `step` minimizing linear merit model inside ||step|| <= rho:
        # Minimize grad_f . s + mu * max(0, max_k(-(c0_k + grad_c_k . s))) over ||s|| <= rho.
        # Solved cleanly by subgradient / active-set projected steps inside the ball ||s|| <= rho.
        var step = List[Float64](length=d, fill=0.0)
        var gnorm = 0.0
        for j in range(d):
            gnorm += grad_f[j] * grad_f[j]
        gnorm = _sqrt(gnorm)

        if ncon == 0:
            if gnorm > 1e-15:
                for j in range(d):
                    step[j] = -rho * grad_f[j] / gnorm
        else:
            # Ensure penalty parameter dominates objective gradient over constraint gradient.
            var max_gc = 1e-8
            for k in range(ncon):
                var nrm = 0.0
                for j in range(d):
                    nrm += grad_c[k * d + j] * grad_c[k * d + j]
                max_gc = max(max_gc, _sqrt(nrm))
            var mu_needed = max(parmu, 2.0 * gnorm / max_gc + 1.0)
            parmu = max(parmu, mu_needed)

            # Exact alternating-projection / projected-gradient solver for the
            # trust-region LP subproblem:
            #   min grad_f . s + parmu * max(0, max_k(-(c0_k + grad_c_k . s)))
            #   s.t. ||s|| <= rho.
            # Project onto each active linear halfspace c0_k + g_k . s >= 0
            # combined with descent along -grad_f, with geometric step decay.
            var best_s = List[Float64](length=d, fill=0.0)
            var best_m = parmu * maxcv[0]
            var alpha = rho
            for _ in range(120):
                # Take descent step along -grad_f.
                if gnorm > 1e-15:
                    for j in range(d):
                        step[j] -= alpha * grad_f[j] / gnorm
                # Project onto all violated linear halfspaces c0_k + g_k . s >= 0.
                for _ in range(6):
                    for k in range(ncon):
                        var ck_lin = cvals[k]
                        var g2 = 0.0
                        for j in range(d):
                            var gkj = grad_c[k * d + j]
                            ck_lin += gkj * step[j]
                            g2 += gkj * gkj
                        if ck_lin < 0.0 and g2 > 1e-24:
                            var corr = -ck_lin / g2
                            for j in range(d):
                                step[j] += corr * grad_c[k * d + j]
                # Project onto trust-region ball ||step|| <= rho.
                var nrm_s = 0.0
                for j in range(d):
                    nrm_s += step[j] * step[j]
                nrm_s = _sqrt(nrm_s)
                if nrm_s > rho:
                    for j in range(d):
                        step[j] *= rho / nrm_s
                # Track best merit point.
                var lin_f = 0.0
                for j in range(d):
                    lin_f += grad_f[j] * step[j]
                var worst_v = 0.0
                for k in range(ncon):
                    var ck_lin = cvals[k]
                    for j in range(d):
                        ck_lin += grad_c[k * d + j] * step[j]
                    if -ck_lin > worst_v:
                        worst_v = -ck_lin
                var mval = lin_f + parmu * worst_v
                if mval < best_m:
                    best_m = mval
                    best_s = step.copy()
                alpha *= 0.94
            step = best_s^

        var step_len = 0.0
        for j in range(d):
            step_len += step[j] * step[j]
        step_len = _sqrt(step_len)

        var improved = False
        if step_len > 0.1 * rho:
            var x_new = List[Float64](capacity=d)
            for j in range(d):
                x_new.append(sim[j] + step[j])
            var f_new = f(x_new)
            var c_new = con(x_new)
            var cv_new = _max_viol(c_new)
            nfev += 1

            var phi_old = fvals[0] + parmu * maxcv[0]
            var phi_new = f_new + parmu * cv_new
            if phi_new < phi_old - 1e-14:
                improved = True

            # Replace the simplex vertex farthest from x0 (among 1..d).
            var far_idx = 1
            var far_dist = -1.0
            for i in range(1, m_vert):
                var d2 = 0.0
                for j in range(d):
                    var dd = sim[i * d + j] - sim[j]
                    d2 += dd * dd
                if d2 > far_dist:
                    far_dist = d2
                    far_idx = i
            for j in range(d):
                sim[far_idx * d + j] = x_new[j]
            fvals[far_idx] = f_new
            for k in range(ncon):
                cvals[far_idx * nc_stride + k] = c_new[k]
            maxcv[far_idx] = cv_new

        if not improved:
            # Also try refreshing any vertex farther than 2*rho from x0 before shrinking.
            var refreshed = False
            for i in range(1, m_vert):
                var d2 = 0.0
                for j in range(d):
                    var dd = sim[i * d + j] - sim[j]
                    d2 += dd * dd
                if d2 > 4.0 * rho * rho and nfev < maxfun:
                    var pt = List[Float64](capacity=d)
                    for j in range(d):
                        var v = sim[j] + (rho if j == i - 1 else 0.0)
                        pt.append(v)
                        sim[i * d + j] = v
                    fvals[i] = f(pt)
                    var ck = con(pt)
                    for k in range(ncon):
                        cvals[i * nc_stride + k] = ck[k]
                    maxcv[i] = _max_viol(ck)
                    nfev += 1
                    if (
                        fvals[i] + parmu * maxcv[i]
                        < fvals[0] + parmu * maxcv[0]
                    ):
                        refreshed = True
                    break
            if not refreshed:
                if rho <= rhoend:
                    converged = True
                    break
                rho = max(0.5 * rho, rhoend)
                # Contract simplex around best vertex to match new trust radius.
                for i in range(1, m_vert):
                    if nfev >= maxfun:
                        break
                    var pt = List[Float64](capacity=d)
                    for j in range(d):
                        var v = sim[j] + (rho if j == i - 1 else 0.0)
                        pt.append(v)
                        sim[i * d + j] = v
                    fvals[i] = f(pt)
                    var ck = con(pt)
                    for k in range(ncon):
                        cvals[i * nc_stride + k] = ck[k]
                    maxcv[i] = _max_viol(ck)
                    nfev += 1

    # Return best feasible-preferring vertex.
    var best = 0
    var best_phi = fvals[0] + parmu * maxcv[0]
    for i in range(1, m_vert):
        var phi = fvals[i] + parmu * maxcv[i]
        if phi < best_phi:
            best_phi = phi
            best = i
    var out_x = List[Float64](capacity=d)
    for j in range(d):
        out_x.append(sim[best * d + j])
    return GlobalOptResult[DType.float64](
        asarray(out_x^, DeviceContext.cpu()),
        fvals[best],
        nit,
        nfev,
        converged,
        "converged" if converged else "maxfun reached",
    )
