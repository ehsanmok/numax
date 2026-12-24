---
title: Performance
section: Reference
order: 5
summary: Per-processor CPU and GPU benchmark measurements, roofline analysis, and where νMAX currently trails LAPACK or cuSOLVER.
---

# Performance

> Companion to [bench/README.md](../bench/README.md), which has the
> cross-language methodology, the per-bench descriptions, and the full
> results table. This page is the architectural framing of those
> numbers: what the kernel is doing, what the ceiling is, and what each
> measurement does and doesn't tell you. For the design intent behind
> the roofline work and the two benchmark bugs that faked a 40%
> codegen deficit, see [`bench/README.md`](../bench/README.md), which
> records both retractions.

## The kernel

The headline benchmark is one line:

```mojo
from numax import FloatLike

def gaussian[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()
```

Run across an n-element `TileTensor` of `float32` via
`numax.core.functional.map[step=gaussian_step]`. It moves 8 bytes per element
(float32 read + float32 write) however it's written, so on a 150 GB/s
machine it's capped at ~18,750 M elem/s. **Most of the surface below is
competing for that bandwidth, not for arithmetic.** That's measured,
not assumed: an identity copy with no arithmetic runs at the same speed
as `gaussian` through the same walk, so the `exp` is free at every size
tested (see `bench/bench_gpu_roofline.mojo`).

## CPU paths

`numax` has two CPU walks:

- **`map`** -- single-thread, native SIMD width via
  `TileTensor.vectorize()`, plus a scalar tail for whatever doesn't
  divide evenly.
- **`map_threaded`** -- the same `step` handed to
  `max.algorithm.elementwise[target="cpu"]`, multi-threaded across CPU
  cores.

The serial path is what every example uses. The threaded path loses
below ~250K elements (dispatch costs more than the work) and wins 3-5x
above ~1M; on an Apple M3 Pro it also beats that machine's own GPU path
until about 16M elements (a crossover that depends on the GPU -- a
discrete card with far more bandwidth moves it down). One behavioral difference to know: the
threaded path flushes denormals to zero (MAX's worker-thread FP
environment, not a `numax` choice). See `bench/bench_elementwise.mojo`.

## GPU path

`map[gpu=True]` is the body of one GPU thread, launched via
`DeviceContext.enqueue_function` with one element per thread, the
default `width=1`. No width wins everywhere. Sweeping `width` in
`{1,2,4,8}` against `block_dim` in `{128,256,512,1024}` at 67M elements,
`width=1` is fastest or tied on Metal and on an A10G, with `width=8` a few
percent behind; on a B200 `width=8` is fastest at every block size, 2.4x
the best `width=1` (757,794 against 310,692 M elem/s, per call). numax does
not ask which device it has, so the wider launch is opt-in, see
[below](#elements-per-device-thread). On an Apple M3 Pro at ~150 GB/s peak bandwidth, the GPU
path reaches **84% of peak** (126 GB/s) at 67M elements; on an NVIDIA
A10G at ~600 GB/s it reaches **~83% of peak** (498 GB/s) at the same
size.

Two measurement shapes matter:

- **Per-call** -- synchronize inside every iteration (the latency of
  one launch-through-completion). Use this when you care about the
  cost of one dispatch, not steady-state throughput.
- **Amortized** -- enqueue all of them and synchronize once (steady-
  state throughput, dispatches pipelined). Use this for measuring the
  kernel itself, not the launch latency.

An earlier results table mixed these across libraries and flattered
PyTorch by ~1.6x; both columns are reported in `bench/README.md` now.

## The "no fusion pass" claim

A `FloatLike` kernel *is* a fused kernel, because composition happens
inside `step` before any tensor walk occurs. `numax` needs no fusion
pass to get the effect -- the user composes inside `step`, and the walk
is one pass over memory. That only holds if callers compose inside
`step` rather than chaining `map` calls, which is a documentation and
API-shape problem more than a codegen one. `bench/bench_fusion.mojo`
measures the cost of getting it wrong at 1.4-3x.

## Cross-language baseline

`bench/{numpy,mlx,torch,cupy,thermite}/` run the identical kernel, sizes,
input values, and warmup/timed-iteration counts as standalone
scripts, on the same Apple M3 Pro. M elem/s, higher is better. Every
one of these also runs on Linux/CUDA (`thermite` on AVX2 rather than
NEON, torch on CUDA rather than Metal; MLX is macOS-only); the tables
below are one machine's numbers, not a statement about which platforms
work.

**CPU-only:**

| n | numax `map` | numax `map_threaded` | thermite (NEON) | NumPy | MLX | torch eager | torch compile |
|---|---|---|---|---|---|---|---|
| 65,536 | 2,348 | 3,744 | 1,706 | 680 | 249 | 1,194 | 576 |
| 262,144 | 2,340 | 2,776 | 1,298 | 660 | 811 | 1,737 | 2,214 |
| 1,048,576 | 2,355 | 11,560 | 1,311 | 511 | 1,586 | 2,165 | 3,544 |
| 4,194,304 | 2,349 | 10,099 | 1,508 | 626 | 1,647 | 2,221 | 4,136 |
| 16,777,216 | 2,343 | 8,736 | 1,627 | 508 | 1,893 | 1,989 | 4,015 |
| 67,108,864 | 2,347 | 9,026 | 1,632 | 493 | 1,954 | 1,935 | 4,046 |

**GPU (same Metal device), per-call sync:**

| n | numax | MLX | torch eager | torch compile |
|---|---|---|---|---|
| 65,536 | 301 | 328 | 200 | 231 |
| 262,144 | 639 | 864 | 715 | 1,007 |
| 1,048,576 | 3,230 | 3,242 | 2,810 | 3,320 |
| 4,194,304 | 7,897 | 3,684 | 3,701 | 9,615 |
| 16,777,216 | 11,722 | 4,514 | 4,792 | 12,332 |
| 67,108,864 | 14,465 | 4,866 | 4,807 | 13,831 |

**GPU (same Metal device), amortized sync:**

| n | numax | MLX* | torch eager | torch compile |
|---|---|---|---|---|
| 65,536 | 1,280 | 899 | 888 | 799 |
| 262,144 | 4,064 | 2,772 | 2,580 | 4,800 |
| 1,048,576 | 13,206 | 2,458 | 4,612 | 9,119 |
| 4,194,304 | 13,902 | 3,776 | 4,423 | 13,080 |
| 16,777,216 | 15,086 | 3,896 | 5,082 | 15,695 |
| 67,108,864 | 15,755 | 3,860 | 4,809 | 14,380 |

\* MLX is lazy, so forcing only the last of ten enqueued ops would time
one kernel instead of ten -- the benchmark has to hold all ten outputs
live instead (ten 268MB buffers at 67M elements), and that memory
pressure makes MLX's amortized number *worse* than its own per-call
one. Read MLX's per-call column; the amortized one is a benchmark
artifact of MLX's execution model, not a speed measurement.

Reading this without treating it as a scoreboard:

- **`numax` and `torch.compile` on MPS are at parity on the GPU**, both
  pressed against the same bandwidth roofline: 15,755 vs. 14,380 M
  elem/s amortized at 67M (84% vs. 77% of peak), 14,465 vs. 13,831
  per-call. They trade wins by a few percent in both directions across
  the sweep, which given run-to-run spread reads as a tie.
- **`numax`'s threaded CPU walk is the fastest CPU number above ~1M**
  (8,700-11,600 vs. `torch.compile`'s 3,500-4,100), and it beats this
  machine's own GPU path until about 16M elements.
- **MLX's GPU path leads at every size up to 16M**, and `numax`
  crosses over only at 67M -- not a claim that `numax`'s GPU codegen is
  categorically ahead of MLX's.
- **NumPy is the slowest CPU baseline at every size**, consistent with
  it not doing the same kind of native SIMD-width dispatch the other
  three do.
- **thermite (Rust NEON)**, the crate this project's pattern was
  originally ported from, is behind `numax`'s CPU path at every size,
  but the two aren't running identical code (different `exp`
  approximations, a runtime ISA dispatch check on every call,
  in-place vs. separate-output-buffer) -- so the gap isn't attributed
  to codegen.

See `bench/README.md` for the two measurement bugs that inflated an
earlier version of this comparison (a benchmark artifact, not a
`numax` change) before drawing further conclusions from these numbers.

## Cross-language baseline, NVIDIA A10G

The same benchmark scripts, same kernel, same sizes, run on an NVIDIA
A10G (23 GB, 300 W, 600 GB/s spec bandwidth) with an AMD EPYC host. CuPy
14.2.0, NumPy 2.5.2, PyTorch 2.13.0+cu130, `thermite` 0.2 on its AVX2
backend. CuPy is CUDA-only, so this is the only table it appears in, the
mirror of MLX being macOS-only and absent here. M elem/s, higher is better;
every column below is from one session so the rows are comparable.

CuPy carries three columns: **eager** (`cupy.exp(-(x * x))`, three kernels),
**fused** (the same under `cupy.fuse()`, one kernel), and **kernel** (a
hand-written `cupy.ElementwiseKernel`). The last is the like-for-like
comparison against a `numax` `step`, which is one fused kernel already.

**GPU, amortized sync:**

| n | numax | CuPy kernel | CuPy fused | CuPy eager | torch compile | torch eager |
|---|---|---|---|---|---|---|
| 65,536 | 17,852 | 6,731 | 6,020 | 1,849 | 1,224 | 2,277 |
| 262,144 | 70,374 | 27,579 | 24,635 | 8,421 | 3,963 | 9,203 |
| 1,048,576 | 68,789 | 52,428 | 52,776 | 18,207 | 18,213 | 25,360 |
| 4,194,304 | 58,753 | 57,718 | 57,403 | 19,476 | 51,489 | 19,301 |
| 16,777,216 | 60,913 | 60,127 | 60,168 | 20,155 | 55,153 | 19,757 |
| 67,108,864 | **61,653** | 61,051 | 61,166 | 20,375 | 56,245 | 19,905 |

**GPU, per-call sync** (67M): numax 61,013, CuPy kernel 60,352, CuPy fused
60,213, CuPy eager 20,239, torch compile 53,670, torch eager 19,803.

**CPU:**

| n | numax `map_threaded` | numax `map` | torch compile | thermite (AVX2) | torch eager | NumPy |
|---|---|---|---|---|---|---|
| 65,536 | 2,228 | 1,732 | 770 | 1,349 | 630 | 283 |
| 1,048,576 | 10,797 | 1,812 | 8,059 | 1,366 | 953 | 401 |
| 16,777,216 | 13,167 | 1,720 | 1,619 | 1,332 | 380 | 307 |
| 67,108,864 | 8,733 | 1,367 | 1,880 | 1,329 | 468 | 316 |

What this machine says, and where it differs from the M3 Pro above:

- **numax is at parity with a hand-written CUDA kernel, and leads
  `torch.compile` by ~10%.** At 67M amortized: 61,653 against CuPy's
  `ElementwiseKernel` at 61,051 and `cupy.fuse()` at 61,166, with
  `torch.compile` at 56,245. The first three sit within 1% of each other at
  82% of the card's peak, which is the roofline — parity, not a win, and
  the point is that a generic `FloatLike` kernel gives up nothing to CUDA C
  written by hand for this expression. On Metal numax and `torch.compile`
  were a tie, so the 10% lead is this device's, not a general claim.
- **CuPy measures the fusion argument directly.** Its eager path is 20,375
  and its fused path 61,166, a ratio of 3.002 against the three passes the
  unfused expression makes. A numax kernel has no eager column to lose,
  because composition happens inside `step` before any tensor walk.
- **It is bandwidth-bound, not compute-bound.** `bench-roofline` puts the
  best configuration at **500.9 GB/s** — ~83% of the card's 600 GB/s spec —
  and an identity copy at 489.10 GB/s against the Gaussian's 489.16 GB/s at
  67M. The `exp` is free; what is left to win is the last ~17% of the memory
  path.
- **Kernel fusion is worth 1.99x on the GPU** at every size tested (1.991 /
  1.981 / 2.000 / 1.997 from 1M to 67M) — two chained `map` calls against one
  `map` with a composed `step`. On the CPU the same change is worth 1.26-1.58x.
- **numax's serial CPU walk matches hand-written Rust SIMD** (1,367 vs
  `thermite`'s 1,329 at 67M) and is 4.3x NumPy. Threaded, it is the fastest
  CPU number at 16M and 67M.
- **The threaded CPU path is noisy on this host** — repeat runs move by a
  factor of two at the same size, and 1M has read anywhere from 3,325 to
  10,797 M elem/s across runs. Read it as a range, not a point.
- **Launch overhead dominates below ~1M.** At 64K the same kernel measures
  61.1 GB/s with a sync inside every iteration against 162.8 GB/s amortized;
  by 67M the two agree (489.6 vs 492.2).


## Accuracy

`bench/accuracy/` (`pixi run accuracy`) measures max absolute, relative,
and ULP error per function per domain against mpmath at 50 decimal
digits. The references are checked in, so the harness runs in the
default Mojo environment with no Python.

The bounds hold. A&S 7.1.26's ~1.5e-7 for `default_erf_approx` measures
1.38e-07; A&S 17.3.36's ~2e-8 for `elliptic_e` measures 1.57e-08 (which
also confirms the `b4` coefficient recovered by fitting, after every
OCR'd copy of the source table turned out to be misdigitized); the Bessel
family lands at 1.6e-08 to 3.9e-08 absolute across both branches and
their blend; the orthogonal polynomial recurrences are exact to within
rounding, at 3 to 253 ULP.

The harness also found what governed the whole table until it was
fixed: Mojo's `std.math` `exp`, `log`, and `erf` are not correctly rounded
at float64 (`exp(1.0)` is wrong from the 13th significant digit, `log`
has a `2e-10` absolute floor, `erf` uses float32 coefficients, while
`sin`, `sqrt` and `erfc` are within a few ulp). `SIMD` now takes those
three from `numax/core/libm.mojo` -- fdlibm's algorithms in SIMD form,
within one ulp -- and every function built on them dropped from `1e-9`
to `1e-15` relative in the same run: `erf` to 2.1e-16, `lgamma` to
2.8e-14, the incomplete gamma and beta to `1e-15`, the real-order Bessel
family to `1e-15`. See `bench/accuracy/README.md` for the full table and
the writeup.

## Cross the tiers past N (dense linalg)

`numax.linalg`'s `Array` tier's `Array[T, n*n]` tier keeps its matrices in
registers -- a compile-time size that keeps them GPU-launchable (one matrix
per SIMD lane, callable from inside `map[gpu=True]`) and lets `T` be `Dual`
or `Compensated`, at the cost of both compile time and register pressure
growing with `n`. Past a certain `n`, the `Tensor` tier -- `numax.linalg`
itself -- wins on raw speed, because its cubic term is MAX's kernel.
`bench/bench_matmul.mojo` measures exactly where, for `matmul` (nanoseconds
per `n x n` product, lower is better; the batched column runs 4 independent
products per call, one per SIMD lane, divided by 4 to stay comparable):

| n | MAX | numax scalar | numax batched (per matrix) |
|---|---|---|---|
| 4 | 102 | 57 | 15 |
| 8 | 143 | 323 | 74 |
| 16 | 366 | 1,870 | 492 |
| 32 | 380 | 14,335 | 3,690 |
| 64 | 900 | 117,440 | 30,170 |

MAX wins from `n = 8` on for a single matrix, from `n = 16` on even
against the 4-wide batched form, and is ~130x ahead by `n = 64`. See
`bench/README.md`'s "Matmul: where MAX overtakes the generic loop" for
the full writeup.

Crossing is `to_tensor` and then the same function name from
`numax.linalg` rather than `numax.linalg`'s `Array` tier. What that gets differs by
operation:

- `matmul`, `matvec`, `batched_matmul` are MAX kernels outright, so the
  table above *is* their number.
- `dot`, `nrm2`, `asum`, `axpy` and `outer` are compositions of MAX
  primitives: the reductions drive `ReduceSum` under the `rowwise`
  scaffolder, the maps go through `elementwise`.
- `cholesky`, `lu_factor`, `qr_factor`, `solve`, `solve_triangular`,
  `cholesky_solve`, `inverse`, `det`, `norm` and `trace` are numax's,
  because MAX ships no factorization on `TileTensor` at any size. They are
  blocked and device-resident: the `O(n^3)` trailing update is a matrix
  product and lands in `linalg.matmul`, while the panel stays
  `O(n * block^2)`.
- `svd`, `eigh`, `eigvals`, `cond`, `pinv` and `tridiagonal_solve` are
  `Array`-only, deliberately -- `numax/linalg/__init__.mojo` has the
  reasoning. Past the crossover they are genuinely missing rather than one
  import away.

### The blocked factorizations, measured

`bench/bench_linalg.mojo` and `bench/bench_linalg_gpu.mojo`, against
`bench/scipy/linalg.py` (LAPACK), `bench/torch/linalg.py` and
`bench/cupy/linalg.py` (cuSOLVER). `float32` throughout, on both
processors, because `linalg.matmul` does not compile for GPU at `float64`
at all and a `float64` CPU table beside a `float32` GPU one would compare
two different computations.

The first row of each table is not a competitor, it is the **ceiling**:
`linalg.matmul` on the same size, which is what a blocked factorization's
cubic term actually calls. The fraction of that row a factorization
reaches is how much of its work went to MAX.

**CPU -- AMD EPYC 7R32, 16 cores / 32 threads, 64 MiB L3.** GFLOP/s at
`n = 1024`, from the standard LAPACK flop counts:

| op | numax | SciPy (LAPACK + OpenBLAS) | numax / SciPy |
|---|---|---|---|
| `matmul` (ceiling) | 776 | 833 | 0.93 |
| `cholesky` | 22.2 | 99.5 | 0.22 |
| `lu_factor` | 20.1 | 43.9 | 0.46 |
| `solve` | 20.4 | 52.6 | 0.39 |
| `qr_factor` | 4.4 at the default block, 9.6 at `block=4` | 12.4 | 0.36-0.77 |

**GPU -- NVIDIA A10G (Ampere).** Same counts, `n = 1024` except `qr`,
which is `n = 512`:

| op | numax | PyTorch (cuSOLVER) | CuPy (cuSOLVER) |
|---|---|---|---|
| `matmul` (ceiling) | 20,459 | 15,342 | 14,995 |
| `cholesky` | 62.5 | 595.0 | 349.9 |
| `lu_factor` | 30.6 | 282.9 | 266.8 |
| `solve` | 28.1 | 257.6 | 257.9 |
| `qr` (n=512) | 8.4 | 80.0 | 79.1 |

**Re-verified under `max-core 26.6` / `mojo 1.1` (`08a161e`), same EPYC
7R32 + A10G box.** Every CPU row above rose 14-44% from the session this
table first recorded -- `matmul`'s own ceiling went 656 to 776 GFLOP/s,
and `cholesky`, `lu_factor`, `solve` and `qr_factor` all improved by more
than that, so the panel side gained on top of the GEMM. The GPU table
holds for every op except `cholesky`, which dropped from 51.0 to
44.6 GFLOP/s (-12.5%, reproduced across two runs) while its own ceiling
and its three siblings -- `lu_factor`, `solve`, `qr` -- sat within a
percent of their prior figures. Root cause: `cholesky`'s device default
tiled the trailing update (`tile = 512`) for a memory saving this
docstring called "nothing measurable" in launch cost -- true at the
previous pin, false at this one, where a fixed `tile` now costs 40% at
`n = 1024` and 3.5x at `n = 4096` in extra launch overhead. `cholesky`'s
device default is now `tile = n` (untiled); the table above already
reflects the fix -- **62.5 GFLOP/s, 22% above the original 51.0** -- and
`numax/linalg/cholesky.mojo`'s docstring carries the full sweep.

Three things to read out of those, in order of how much they matter:

1. **The GEMM is not the problem.** MAX's `matmul` reaches 79% (now 93%)
   of OpenBLAS on CPU and *beats* cuBLAS's FP32 path on the A10G -- 20.5
   against 15.3 TFLOP/s. It is also less accurate on the same product
   (max residual 8.4 against cuBLAS FP32's 3.4, where cuBLAS with TF32
   enabled gives 18.2 at 25.2 TFLOP/s), so MAX's `float32` GEMM sits
   between the two vendor paths on both axes. Either way, a factorization
   at 63 GFLOP/s on a device whose GEMM does 20,000 is not being held back
   by the multiply.
2. **The gap is the panel and the launch count.** Every block step is a
   single-block panel kernel -- one SM on the GPU, effectively serial on
   CPU -- followed by a host-side launch of the trailing GEMM. At
   `block = 32` and `n = 1024` that is 32 dependent launches around 32
   panels, and the panels are `O(n * block^2)` of work that no GEMM
   touches. cuSOLVER's advantage is a parallel panel, not a better GEMM.
   On Metal the first-order cost inside the panel turned out to be its
   own reductions, not its single block: the serial thread-0 folds are
   now threadgroup trees (the Metal section below), which took a 2,048
   LU from 90 ms to 36 without a second block. A multi-block panel needs
   a grid-wide barrier per column, which Metal does not offer; split into
   launches it would cost more per column than the panel now does.
3. **The best block size is small, and for QR it shrinks with `n`.**
   Measured at `n = 1024`: `cholesky` 22.99 ms at `block=32` against 29.66
   at 16 and 30.11 at 64; `lu_factor` 41.43 ms at 16 against 43.87 at 8 and
   58.31 at 32; `qr_factor` 168 ms at `block=4` against 203 at 8, 359 at 16
   and 1502 at 128. Bigger blocks make the panel quadratically more
   expensive faster than they make the GEMM more efficient, which is the
   signature of point 2. This sweep predates the panel work, and the
   defaults have moved since: `cholesky` and `lu_factor` are now 64 and 32
   on the host, 32 and 16 on a device. `qr_factor` is 48 on the host since its
   panel is factored in a dense copy; on the Xeon 8559C, 16 takes
   6.1 ms against 9.7 at `n = 512` and 56 against 45 at `n = 1024`, so pass
   `block=16` for small matrices.

### BLAS-1 on `Tensor`

Bandwidth, not arithmetic, so GB/s over the traffic each operation must
move. At `n = 67M` (256 MiB, past this box's L3 either way):

| op | numax CPU | SciPy CPU | numax A10G | PyTorch A10G | CuPy A10G |
|---|---|---|---|---|---|
| `dot` | 70.6 | 27.9 | 298.9 | 503.9 | 244.9 |
| `nrm2` | 71.1 | 13.9 | 169.2 | 495.9 | 163.5 |
| `asum` | 67.4 | 48.5 | 169.1 | 161.2 | 163.5 |
| `axpy` | 57.9 | 78.3 | 444.0 | 475.8 | 292.8 |

The reductions on CPU beat OpenBLAS's own level-1 routines by 1.4-5x,
which is the clearest single payoff of routing them through MAX's
`rowwise` scaffolder: `sdot` and `snrm2` are one thread, `ReduceSum` under
`rowwise` is all 16 cores. On the GPU they land between CuPy and PyTorch.

`axpy` is the exception and the reason is its signature, not its kernel:
it returns a new vector rather than updating `y` in place, so every call
allocates and first-touches 256 MiB. Re-verified under `max-core 26.6` /
`mojo 1.1`: `axpy` rose from 25.3 to 57.9 GB/s on the CPU and 342.4 to
444.0 on the A10G, while `dot`/`nrm2`/`asum` held within a couple percent
on both -- closing more than half its old gap to OpenBLAS's in-place
`saxpy`. The ms breakdown below predates this run and was not re-split;
the direction is consistent with the allocation path getting cheaper
rather than the reduction itself. Measured directly at `n = 16M`: the
whole call is 8.5 ms, the `elementwise` pass alone is 4.3 ms and the
zeroed allocation alone is 4.7 ms. Half the time is the allocation, which
is why OpenBLAS's in-place `saxpy` is ahead on CPU. Reuse the result
tensor if this is on a hot path.

Note also the `n = 16M` row of the raw tables: 16M `float32` is exactly
64 MiB, this box's L3, so the CPU reductions there read out of cache and
report 264-362 GB/s. That is a cache number and it is in the harness on
purpose, sitting next to a memory-resident one.

### The same sweep on an Apple M3 Pro

The linalg tables above are an EPYC host and an A10G. This one is the
**Apple M3 Pro** this library is developed on -- 12 cores (6P + 6E), an
18-core GPU, 36 GB unified, ~150 GB/s -- and it is a different machine, so
nothing here may be read across into the tables above. `float32`,
`n = 1024`, GFLOP/s from the same LAPACK counts.

Two things about the baselines matter before the numbers. SciPy here links
**Apple Accelerate**, not OpenBLAS, so LAPACK runs on the AMX coprocessor
and every CPU row is a harder target than the EPYC table's: Accelerate's
`cholesky` is 248 GFLOP/s where OpenBLAS's was 99.5. And on the GPU side
**MLX has no linalg on the device at all** -- `cholesky`, `lu_factor`,
`qr` and `solve` each refuse a GPU stream with "not yet supported on the
GPU" -- so PyTorch's MPS backend is the only Metal baseline there is, and
numax's factorizations being device-resident on Metal has no MLX
counterpart to be compared against.

**CPU -- Apple M3 Pro, SciPy 1.18.1 on Accelerate:**

| op | numax | SciPy (LAPACK + Accelerate) | numax / SciPy |
|---|---|---|---|
| `matmul` (ceiling)* | 1,475 | 1,393 | 1.06 |
| `cholesky` | 83.4 | 280.1 | 0.30 |
| `lu_factor` | 86.9 | 231.9 | 0.37 |
| `solve` | 80.3 | 162.8 | 0.49 |
| `qr_factor` | 37.6 | 52.0 | 0.72 |

\* Not a kernel comparison: both are Apple Accelerate's `cblas_sgemm`. See
the first bullet below.

**Metal -- the same machine's 18-core GPU, PyTorch 2.13.0 on MPS:**

| op | numax | PyTorch (MPS) | numax / PyTorch |
|---|---|---|---|
| `matmul` (ceiling) | 1,800 | 1,143 | **1.57** |
| `cholesky` | 65.2 | 125.0 | 0.52 |
| `lu_factor` | 18.8 | 51.5 | 0.36 |
| `solve` | 16.8 | 20.9 | 0.80 |

**BLAS-1, GB/s at `n = 67M`** (256 MiB, past any cache on this box):

| op | numax CPU | SciPy CPU | numax Metal | PyTorch MPS |
|---|---|---|---|---|
| `dot` | 113.8 | 102.3 | 115.3 | 121.8 |
| `nrm2` | 89.2 | 29.8 | 106.2 | 4.3 |
| `asum` | 116.0 | 72.1 | 106.2 | 39.0 |
| `axpy` | 91.5 | 109.6 | 58.0 | 116.8 |

What this machine says:

- **The CPU ceiling row is Accelerate, reached through MAX.** MAX's CPU
  `matmul` dispatches to Apple's `cblas_sgemm` whenever the target is macOS
  and every operand is `float32`
  (`linalg/matmul/cpu/apple_accelerate.mojo`), which is exactly this table.
  So numax and SciPy are calling the *same* GEMM here and the 1,475 against
  1,393 is call overhead, not a better multiply. The dtype sweep shows it
  plainly: at `float64`, where the gate does not fire and MAX uses its own
  kernel, MAX is 264 GFLOP/s against Accelerate's `dgemm` at 365 -- 0.72x,
  in line with the 0.79x of OpenBLAS on the EPYC. A 5.6x `float32`/`float64`
  ratio where the lane count alone predicts 2x is the signature.

  That is a better statement of the problem than a win would be: on this
  machine numax's factorizations and LAPACK's are built on the identical
  GEMM, so the whole `cholesky` gap of 46 against 248 belongs to the blocked
  algorithm around it and none of it to the multiply.
- **MAX's Metal GEMM does beat PyTorch's**, 1,800 against 1,143. The
  Accelerate gate is under `matmul/cpu/`, so the device path is MAX's own
  kernel and this one is a like-for-like comparison.
- **The BLAS-1 reductions beat Accelerate by 1.7-3.2x**, the same result
  the EPYC table reports against OpenBLAS and for the same reason:
  `ReduceSum` under MAX's `rowwise` scaffolder threads and `sdot`/`snrm2`
  do not. On Metal `nrm2` is 25x PyTorch's, which is a statement about
  PyTorch's MPS reduction rather than about numax.
- **`solve` on Metal is at 0.81 of PyTorch**, the closest any factorization
  comes to parity on either processor.
- **The factorizations otherwise trail, and the ceiling row is why they
  cannot be read as a fraction of it.** See the next section: a blocked
  factorization's trailing update is a rank-`block` GEMM, not a square one,
  and the two run at very different speeds.
- `cholesky` and `lu_factor` move by 5-10% between runs at `n = 1024` on
  this box. Read them as ranges, not points.
- **The host factorizations are 1.2-1.8x faster than when this page first
  carried them**, and the rows above are the current numbers. `cholesky`
  went 46.0 -> 83.4, `lu_factor` 67.1 -> 86.9, `solve` 65.9 -> 80.3, over
  six changes measured one at a time: `pack_block` copying at the SIMD
  width, `trsm_right_lower_t`'s inner dot vectorized, the trailing update
  restricted to the lower triangle, the panel solves handed to
  `parallelize` because `elementwise` was running them on one core, LU's
  panel made recursive, and the block defaults retuned after each. The
  `parallelize` one was worth more than the other five together. A seventh
  change then moved `qr_factor` 34.0 -> 37.6 on its own, by staging `C`
  through `pack_block` instead of a scalar `elementwise` walk. An eighth
  -- the block step's nine launches cut to seven, and to six on the
  solve path -- moved nothing measurable: 39.8 ms before against 38.3
  and 40.5 in two runs after at `n = 1024`, and on Metal 39.3 -> 38.9 ms
  at `n = 512`, all inside the run-to-run band. `axpy`
  moved separately, 70.2 -> 91.5 GB/s on the host and 23.9 -> 58.0 on
  Metal, by not zeroing a buffer it overwrites.
- Every block default was measured after the change that moved it, and
  each change moved it again -- `cholesky`'s host block went 32 -> 48 -> 64
  over three commits as successive terms got cheaper. The
  `bench_linalg.mojo` sweep is what found each, and it still runs, so the
  next change to a panel or a solve should re-run it rather than assume
  these survive.
- **QR's block sweep has inverted on this machine.** `block = 16` now
  beats `block = 4` at `n = 1024` -- 37.6 GFLOP/s against 26.8, where the
  EPYC sweep below had the small block ahead. The panel work is what moved
  it, so the "pass `block` explicitly for a large QR" advice in the EPYC
  section is an EPYC statement and should not be read across.
- **What is left, in the order the profile puts it.** Cholesky is bounded
  by its trailing GEMM at ~68% of a much shorter run, and with the flops
  already halved the rest of that distance is GEMM shape rather than waste.
  LU is still bounded by its panel even after the recursion. QR's launch
  count has been cut and turned out not to be the cost: `larft`
  builds `T^T` directly instead of a pack transposing it, one
  `pack_reflectors` writes `V` and `V^T` together (the second
  materialized orientation is structural -- `matmul` transposes `b` and
  never `a` -- but the second launch was not), and a block spanning full
  rows is read in place rather than staged. Seven launches per step, six
  on the solve path, and the tables did not move, which is the
  measurement the backlog item was waiting for: at `n = 512` on Metal a
  QR is 32 steps, so the 64 launches removed were well under a
  millisecond of a 39 ms run, and the rest is the single-block panel.
  What remains for QR is that panel, and `T` rebuilt on every `q()` and
  `solve()`, which `numax/linalg/qr.mojo`'s own docstring argues against
  changing (`nb^3 / 3` against the products it enables) and which needs
  measuring before it is.

### Scaling with n

Every linalg table above this one is a single size. `n = 1024` was the
largest the harness had ever instantiated, so "numax is only useful for
small tensors" had no measurement against it either way. The sweep now
runs the four factorizations to **n = 4096** on the CPU and to **n = 2048**
on Metal, and the answer is the opposite of the critique: the ratio to
LAPACK **rises** with `n`, because a blocked factorization's trailing
update is `O(n^3)` in `linalg.matmul` while its panel is `O(n^2 block)` on
one core.

**CPU -- Apple M3 Pro, `float32`, numax `bench-linalg` against SciPy
1.18.1 on Accelerate (`bench-scipy-linalg`), best of four numax runs and
two SciPy runs, load average 2.3 to 5.3 with no other process above 1% of
a core.** Each cell is `numax GFLOP/s / LAPACK GFLOP/s`:

| `n` | `cholesky` | `lu_factor` | `solve` | `qr_factor` |
|---|---|---|---|---|
| 128 | 0.14 | 0.18 | 0.35 | 0.75 |
| 256 | 0.10 | 0.21 | 0.29 | 0.81 |
| 512 | 0.17 | 0.23 | 0.36 | 0.58 |
| 1,024 | 0.23 | 0.32 | 0.54 | 0.66 |
| 2,048 | 0.26 | 0.33 | 0.48 | 0.78 |
| 4,096 | **0.41** | **0.42** | 0.50 | 0.69 |

and the absolute numbers behind them (GFLOP/s, numax then LAPACK):

| `n` | `cholesky` | `lu_factor` | `solve` | `qr_factor` | `matmul` ceiling |
|---|---|---|---|---|---|
| 128 | 7.3 / 52.3 | 7.6 / 42.4 | 7.7 / 22.2 | 12.1 / 16.1 | 558 / 882 |
| 256 | 15.7 / 151.8 | 20.1 / 97.6 | 17.8 / 60.5 | 19.1 / 23.5 | 1,030 / 1,293 |
| 512 | 40.6 / 234.4 | 42.4 / 180.4 | 40.4 / 112.3 | 22.2 / 38.4 | 1,412 / 1,600 |
| 1,024 | 81.1 / 356.8 | 84.4 / 263.0 | 86.2 / 160.9 | 35.9 / 54.1 | 1,487 / 1,406 |
| 2,048 | 113.0 / 436.9 | 116.7 / 355.1 | 116.6 / 241.3 | 57.9 / 74.0 | 1,442 / 1,550 |
| 4,096 | 140.2 / 339.7 | 137.5 / 331.6 | 130.4 / 261.6 | 58.3 / 84.8 | 1,324 / 1,386 |

numax's own throughput rises by **19x** from `n = 128` to `n = 4096` on
`cholesky` (7.3 to 140.2 GFLOP/s) and 18x on `lu_factor`, while LAPACK's
rises 6.5x and 7.8x and then turns over at 4096. That turn is why the last
row's ratios jump: Accelerate loses ground at 4096 (`cholesky` 436.9 to
339.7) where numax does not, so part of the final gain is LAPACK falling
back rather than numax pulling forward. The honest summary is that the gap
narrows steadily from `n = 256` on and is roughly halved across the sweep.

The `n = 128` column is the one to distrust in both directions. LAPACK's
`cholesky` there measures 52.3 GFLOP/s against 151.8 at `n = 256` -- call
overhead, not arithmetic -- and numax's `qr_factor` ratio of 0.75 at 128
and 0.81 at 256 is the same effect on the other side. Nothing at `n = 128`
is measuring a factorization.

`qr_factor` is the row that does not improve. It sits between 0.58 and
0.81 with no trend, and at `n = 4096` it is the only routine still under
60 GFLOP/s. **It is not the block default.** A sweep on the same M3 Pro,
`float32`, best of four, idle machine (GFLOP/s):

| `n` | `block = 4` | 8 | **16** | 32 |
|---|---|---|---|---|
| 512 | 15.0 | 17.9 | **22.3** | 13.8 |
| 1,024 | 21.9 | 31.7 | **33.9** | 21.1 |
| 2,048 | 28.5 | 47.3 | **53.6** | 35.2 |

`16` is the best width at every size, so the EPYC finding that the best
QR block shrinks with `n` does not carry to this machine, and the default
stays. What holds the row down is the one-block `geqr2_panel`, whose
`O(m * block^2)` every reflector pays in full whatever the width -- the
multi-SM panel work, not a tuning constant.

**Metal -- the same M3 Pro's 18-core GPU, `float32`, `bench-linalg-gpu`
against PyTorch 2.13.0 on MPS (`bench-torch-linalg`).** A separate
processor and a separate baseline, so no cell here may be read against a
cell above. Every cell below is one session on an idle machine on AC
power (2026-09-29, `main` at `ce8efce`, the MAX 26.6 pin), numax first
and PyTorch straight after. Each cell is `numax GFLOP/s / PyTorch-MPS
GFLOP/s`:

| `n` | `cholesky` | `lu_factor` | `solve` | `qr_factor` |
|---|---|---|---|---|
| 256 | 0.26 | 0.86 | 0.82 | 0.76 |
| 512 | 0.34 | **1.05** | **1.34** | **1.65** |
| 1,024 | 0.45 | **1.04** | **2.24** | -- |
| 2,048 | 0.52 | 0.84 | **2.61** | -- |

and the absolute numbers (GFLOP/s, numax then PyTorch MPS):

| `n` | `cholesky` | `lu_factor` | `solve` | `matmul` ceiling |
|---|---|---|---|---|
| 256 | 1.9 / 7.4 | 2.6 / 3.0 | 2.0 / 2.4 | 63 / 172 |
| 512 | 10.8 / 32.0 | 13.2 / 12.6 | 10.1 / 7.5 | 369 / 992 |
| 1,024 | 50.3 / 111.0 | 55.6 / 53.5 | 42.6 / 19.0 | 1,232 / 2,252 |
| 2,048 | 159.9 / 307.6 | 151.1 / 179.3 | 127.8 / 48.9 | 2,786 / 4,613 |

The same shape, more steeply: numax's Metal `cholesky` goes from 1.9 to
159.9 GFLOP/s across three doublings, an **83x** rise, because the
panel's single-thread-block kernel and its per-step launch latency are a
fixed cost that `n^3` of GEMM eventually buries. `potrf_diag` has no
cross-thread fold to turn into a tree, which is why the threadgroup
change below left it where it was.

**The `matmul` ceiling at `n <= 512` is about half the row recorded at
the MAX 26.5 pin** (137 and 734 GFLOP/s then, 63 and 369 now, repeated
in a second run), while PyTorch's did not fall. It is not numax's
`TensorLike` move (`e6de76e`), which changed the tile type `matmul`
hands `linalg.matmul`: a minimal best-of-60 loop over `matmul[gpu=True]`
gives 61 and 443 GFLOP/s at `08a161e`, the first commit on MAX 26.6 and
before that move, against 64 and 489 at `ce8efce`. So the drop arrived
with the 26.6 pin (or with the machine); the 26.5 environment was not
rebuilt to separate the two. The factorization cells barely feel it:
their trailing updates are rank-`block` products, never the square one.

**Every device allocation paid a round trip, and the table above predates
the fix.** The zeroing constructor behind `zeros`, `zeros_dyn` and every
routine's scratch queued `enqueue_memset` and then synchronized. The
synchronize exists for a host tensor's direct-pointer reads; a device
tensor is only read through a mapping, which orders itself, so it was
about 100 us per allocation on Metal for nothing (a raw
`enqueue_create_buffer` is ~5 us, a memset ~130 us, an empty synchronize
~100 us, measured in isolation). Synchronizing on the host only, the
same `bench-linalg-gpu` straight after the table's session reads, numax
before and after in GFLOP/s at `n = 256 / 512 / 1,024 / 2,048`:
`cholesky` 1.9 / 10.8 / 50.3 / 159.9 to 2.3 / 12.4 / 52.4 / 164.0,
`lu_factor` 2.6 / 13.2 / 55.6 / 151.1 to 3.0 / 15.1 / 60.1 / 161.2,
`solve` 2.0 / 10.1 / 42.6 / 127.8 to 2.3 / 11.3 / 45.3 / 133.5. The
gain is largest where allocation is the larger share, small `n`; the
PyTorch column was not re-run, so read these against numax's own row,
not as new ratios. What remains at small `n` is per-launch and
per-memset overhead (`findings.mdc`, "Staging `potrf_diag`").

**What moved `lu_factor`, `solve` and `qr_factor` was the panels'
reductions moving into threadgroup memory** (`f940ce1`, measured then
in a session where another process held one CPU core; the cells above
re-measure it idle and agree). The single-block panels had
thread 0 fold every thread's candidate serially -- in `getrf_panel` by
re-reading each candidate's magnitude from global memory, 256 dependent
loads per column -- and a Metal `getrf_panel` over a 16-column panel was
0.66 ms, about 40 microseconds a column. A halving tree over
`(magnitude, row)` pairs in threadgroup memory (`_block_sum` for the
norms in `geqr2_panel`, `sytd2_column` and `gebd2`) took it to 0.22 ms,
and `lu_factor` at `n = 2048` from 90 ms to 36: `lu_factor` went from
0.35-0.38 of PyTorch to 0.75-1.03, `solve` passes it from `n = 512` and
is 2.65x ahead at 2048, and `qr_factor` is 1.65x ahead at 512.

`trsyl_column`, the per-column kernel behind `solve_sylvester` and the
Lyapunov solvers, kept the same serial shape after that change: thread 0
summed every thread's four partial dot products from a global scratch
row, once per block row of `R`. Through `_block_sum`'s tree, four lanes
at a time, `solve_sylvester[gpu=True]` at `n = 256`, `float32`, went from
1,413 ms to 652 on the M3 Pro's GPU, of which the two device `schur`
calls are about 380 ms either way (`pixi run bench-solvers-gpu`).

**The two `qr_factor` cells are blank on purpose.** PyTorch's MPS
`linalg_qr` is limited to `min(m, n) <= 512` and silently falls back to
the CPU above it (it warns, and the warning is in the harness output), so
its `n = 1024` and `n = 2048` rows are CPU numbers. Putting them in a
Metal column would be exactly the CPU/GPU mixing this page forbids, so
they are left out rather than quietly compared.

### The 0.2 surfaces, measured

Everything the `Tensor` tier gained in 0.2 shipped with a `ponytail:` note
naming its ceiling and no number saying how far away that ceiling was.
These are the numbers: the same **Apple M3 Pro**, `float32`, numax
against SciPy 1.18.1 on Accelerate, one processor per row. The harnesses
are `bench_linalg.mojo`'s new spectral table and the three new files
`bench_signal.mojo`, `bench_interpolate.mojo`, `bench_stats.mojo`, each
with a `bench/scipy/` baseline printing the same columns from the same
data.

**Spectral, `n = 1024`** (ms per call; GFLOP/s from Golub and Van Loan's
counts, so the two columns are comparable to each other and to the
factorization table above, not to a flop counter). Re-measured after the
whole A-lane landed: `bench-linalg` against `bench-scipy-linalg`, **Apple
M3 Pro**, `float32`, best of four numax runs and two SciPy runs, load
average 2.3 to 5.3 with no other process above 1% of a core. A spectral
row's four samples span up to 1.3x -- more than any factorization row --
so the third digit is not a measurement:

| op | numax ms | numax GFLOP/s | LAPACK ms | LAPACK GFLOP/s | numax / LAPACK | was (0.2 draft) |
|---|---|---|---|---|---|---|
| `eigvalsh` | 94 | 15.2 | 39.0 | 36.7 | **0.41** | 0.11 |
| `eigh` | 199 | 48.5 | 88.8 | 108.9 | **0.45** | 0.015 |
| `svdvals` | 151 | 18.9 | 51.2 | 55.9 | **0.34** | 0.022 |
| `svd` | 1,583 | 14.9 | 89.1 | 265.0 | 0.056 | 0.002 |
| `eigvals` | 203 | 52.9 | 142.4 | 75.4 | **0.70** | 0.056 |
| `schur` | 351 | 76.5 | 158.9 | 168.9 | **0.45** | 0.021 |

The last column is the table this section shipped with, and every row
above it is the same call on the same machine, so the two columns are a
before and an after: **`eigh` is 30x faster than it was** (6,101 ms to
199), `svd` 26x (41,465 to 1,583), `schur` 6.9x, `eigvals` 2.7x,
`eigvalsh` 2.5x, `svdvals` 1.55x. What moved them is in the record below.

Against the targets the plan set for this work: `eigh` was to reach 0.25
of LAPACK and reaches 0.45; `eigvalsh` was to reach 0.2 and reaches 0.28;
`schur` was to improve with its ceiling stated and improved 7.5x.
**`svd` was to reach 0.08 and reaches 0.056, so that one is missed**, for
the reason the next paragraph gives.

**What each row is waiting on now**, which is no longer the band
iteration in any of them:

- **`svdvals` and `eigvalsh` now reduce in two stages; `svd` and `eigh`
  still pay the one-stage reduction.** `gebrd` is two whole-matrix
  products per column (`A v` and `A u`), about 1,450 ms of both SVD rows
  at `n = 1024`, and `sytrd` is one (`A v`), 142 ms of `eigvalsh`. No
  panel width removes a whole-matrix `matvec`, so the values-only routines
  go through `numax/linalg/_twostage.mojo`: block-reflector panels to a
  band of width 16 with every trailing update a product, then LAPACK's
  `dgbbrd`/`dsbtrd` bulge chase on the host, at `float64` whatever the
  input's `dtype`. Re-measured with LAPACK beside them: `svdvals` 1,459 ms
  to 151 (0.034 to 0.34) and `eigvalsh` 142 to 94 (0.28 to 0.41). The
  vector routines keep the one-stage reductions, because accumulating
  stage 2's Givens rotations into `U`/`V` or `Q` is its own `O(n^3)`; that
  accumulation is what `svd` at 0.056 is waiting on.
- **`eigh` is the one row where the reduction is no longer most of the
  run**: 199 ms against `eigvalsh`'s 142 at the same block, so the
  vectors -- the windowed rotation GEMMs plus `orgtr`'s panel walk --
  cost about 57 ms for `9n^3` of work. That is the shape the whole
  accumulation design was for.
- **`schur` and `eigvals` now run LAPACK's multishift QR.** The two rows
  were 920 and 1,056 ms (0.15 and 0.16) while the host iteration was the
  double-shift Francis loop, five sixths of `eigvals`. Above `n = 75` it
  is now `dhseqr`'s small-bulge multishift QR with aggressive early
  deflation (`numax/linalg/_multishift.mojo`), whose window updates are
  products, and the two rows were re-measured with LAPACK's beside them:
  203 and 351 ms, 0.70 and 0.45. `eigvals` is now mostly the `lahr2`
  reduction (about 146 ms); `schur` adds `.q()` and the `Q Z_h` product.

**`float32` residuals are LAPACK's too**, and on three rows better.
numax's trace gap on `eigvalsh` at `n = 1024` is 0.067 against
Accelerate's 0.375, its `eigvals` gap 0.202 against 0.833 and its `schur`
residual 0.0100 against 0.0188; `svd` is a tie at 0.0106 against 0.0100,
and the two numax loses are `eigh` at 1.5e-3 against 2.7e-4 and `svdvals`
at 7.9e-7 against 3.8e-8. All at the same precision, not a wider one: the
band iteration runs at the caller's `dtype` throughout (`_tql` is generic
over it and `sytrd` hands it `List[Scalar[dtype]]`), and there is no
`float64` promotion anywhere in these routines.

**Every row above is `gpu=False`; the device path is correct but not yet
measured.** Through 0.2 the same routines named with `gpu=True` returned
wrong answers on Metal and were refused by a `comptime assert`. The panel
kernels forwarded by-reference closures into device launches, where the
captured scalars read as zero; they capture by value now, and
`tests/gpu/linalg/test_spectral_gpu.mojo` holds every spectral routine to
the host answer at `float32`. See "What is not measured" below.

**How it got here.** The four changes that produced the after column,
each measured back to back against the commit before it on the same
machine, are kept as the record of which term each one moved.

`sytrd` through a `latrd` panel, and then `latrd_w`'s own `O(n j)`
arithmetic off the single thread block -- the `2j + 1` reductions one task
each and the `w` build one task per row, two `parallelize`s on the host
and two `elementwise`s on the accelerator. `n = 1024`, `float32`, twice
and taking the smaller, the machine not otherwise quiet:

| `block` | `sytrd` before | after | `eigvalsh` before | after | `eigh` before | after |
|---|---|---|---|---|---|---|
| 8 | 109.2 | 111.0 | 117.0 | 120.4 | 460.5 | 469.4 |
| 16 | 120.7 | 117.9 | 127.0 | 130.9 | 283.5 | 287.2 |
| 32 | 146.6 | 150.0 | 157.7 | 156.9 | 272.5 | 275.4 |
| 64 | 197.3 | 189.1 | 206.4 | 189.1 | 304.9 | 287.7 |

The slope there is the panel's own arithmetic and not a scheduling
artifact, and what the threading buys is the wide end, where the serial
term was large enough to beat the dispatch. Below `_LATRD_MIN_WORK` a
`parallelize` per column costs more than the work it spreads, so narrow
panels stay on the serial path; the threshold is an absolute work count,
so the same code threads a narrower panel as `n` grows.

`gebrd` through a `labrd` panel, the two rank-one updates per column
deferred into two GEMMs per panel. Same method, `n = 1024`:

| `block` | `gebrd` before | after | `svdvals` before | after | `svd` before | after |
|---|---|---|---|---|---|---|
| 16 | 2,361 | 1,650 | 2,348 | 1,693 | 2,913 | 2,227 |
| 32 | 2,355 | 1,740 | 2,392 | 1,733 | 2,654 | 2,059 |
| 64 | 2,419 | 1,769 | 2,371 | 1,783 | 2,646 | 2,002 |

About 27% off `gebrd` and `svdvals` and 23% off `svd`, and the reason is
traffic rather than flops: the unblocked reduction made four passes over
the matrix per column and the panel defers both subtracts, leaving two.
The sweep is nearly flat in `block` because `gebrd`'s panel corrections
are `O((m + n) j)` against two whole-matrix passes rather than one; 32
stays the default, between `gebrd`'s own best at 16 and `svd`'s at 64.

`hessenberg` through a `lahr2` panel, the panel's `V`, `T` and
`Y = A V T` accumulated per column and the two-sided update deferred into
one `transpose_b=True` GEMM on the right and `larfb`'s three on the left.
Measured on the `_general` fixture, alternating binaries, three rounds
each and taking the minimum, `n = 1024`, load average 4.8 to 8.8:

| | before | after |
|---|---|---|
| `hessenberg`, `block = 16` | 1,474 | 108 |
| `hessenberg`, `block = 32` | 1,461 | 146 |
| `hessenberg`, `block = 64` | 1,457 | 199 |
| `eigvals`, `block = 16` | 2,261 | 915 |
| `eigvals`, `block = 32` | 2,263 | 924 |
| `eigvals`, `block = 64` | 2,280 | 999 |
| `schur`, `block = 32` | 2,442 | 1,099 |

The `before` column repeats because `block` reached only `.q()` there and
neither `hessenberg` nor `eigvals` forms `Q`; the spread across its three
rows is the honest error bar on the column. A factor of ten on the
reduction, for the reason the `labrd` paragraph gives at a factor of four
thirds. 32 stays the default because `eigvals` is nearly flat across it
and because the same number is `.q()`'s panel width, which `schur` forms.

And the `2n x 2n` Golub-Kahan doubling is gone: `_bdsqr` chases the
bidiagonal itself and pushes a rotation into each of two batches, so
`U_B^T` and `V_B^T` are accumulated at width `n` instead of the
eigenvectors of a `2n` tridiagonal being de-interleaved afterwards. Same
method, `n = 1024`, load average 3.8 to 9.5:

| `block` | `svdvals` before | after | `svd` before | after |
|---|---|---|---|---|
| 16 | 1,621 | 1,615 | 2,034 | 1,686 |
| 32 | 1,644 | 1,648 | 1,949 | 1,768 |
| 64 | 1,704 | 1,691 | 1,949 | 1,752 |

Nine to seventeen per cent off `svd` and nothing off `svdvals`, and both
are the honest numbers: a values-only sweep pushes no rotation, so the
doubling only ever cost it tens of milliseconds of band arithmetic, while
the vectors were paying for stripes four times the area. Anyone reading
"four times fewer rotations" as a factor on the call should read the
`svdvals` row first.

**Convolution -- where `fftconvolve` overtakes `convolve`** (µs per call,
`full` mode; the two numax rows at each `(m, k)` agree to `1e-6`, and so
do SciPy's). Re-measured on a quiet machine after the engine change,
best of two runs each, **Apple M3 Pro**, `float32`, load average 3.2 to
6.0 with no other process above 1% of a core:

| `m` | `k` | numax direct | numax FFT | SciPy direct | SciPy FFT |
|---|---|---|---|---|---|
| 4,096 | 8 | 12.7 | 272 | 5.8 | 44.9 |
| 4,096 | 32 | 59.2 | 272 | 31.0 | 44.7 |
| 4,096 | 128 | 319 | 272 | 45.4 | 44.8 |
| 4,096 | 512 | 1,743 | 275 | 126 | 45.1 |
| 4,096 | 2,048 | 7,870 | 271 | 635 | 52.6 |
| 65,536 | 8 | 83.0 | 5,638 | 58.5 | 749 |
| 65,536 | 32 | 329 | 5,602 | 458 | 752 |
| 65,536 | 128 | 1,761 | 5,579 | 679 | 784 |
| 65,536 | 512 | 9,902 | 5,581 | 1,937 | 787 |
| 65,536 | 2,048 | 43,656 | 5,514 | 11,060 | 475 |

**The crossover, which is what this table is for**: numax's transform
route overtakes its direct one at about **`k = 110` at `m = 4,096`** and
**`k = 310` at `m = 65,536`**, against SciPy's `k ~ 128` and `k ~ 165` on
the same runs. So the acceptance target of `k <= 128` is met at the
smaller length and missed at the larger, and the reason is the row above:
numax's direct convolution is competitive (it *beats* SciPy's at
`m = 65,536, k = 32`, 329 µs against 458) while its transform is 5-12x
behind `pocketfft`, so the ratio that sets the crossover is the transform's.
`numax/signal/convolution.mojo`'s docstring carries these two numbers.

**The engine is fused and radix-4**, and the launch count is the whole of
the change: `1 + ceil((log2(n) - 6) / 2)` rather than `log2(n) + 1`, so 7
launches at `n = 2^18` where there were 18, and 1 at every `n <= 64`. One
kernel does the bit-reversal gather and the first six stages in 128
registers, each pair of stages after it is one radix-4 kernel over `n/4`
butterflies, and the inverse `1/n` rides on the last kernel's stores
instead of a pass of its own.

**Against `pocketfft`** (`bench-fft` against `bench-scipy-fft`, same
machine and session, best of two numax runs; numax's figure is the timed
call minus that size's `input` row, which is the buffer construction every
transform here consumes):

| `n` | numax `fft` | SciPy `fft` | ratio | numax `rfft` | SciPy `rfft` | ratio |
|---|---|---|---|---|---|---|
| `2^10` | 16.5 | 4.0 | 4.1 | 15.2 | 4.1 | 3.7 |
| `2^12` | 49.8 | 10.6 | 4.7 | 39.8 | 8.8 | 4.5 |
| `2^14` | 173 | 42.5 | 4.1 | 158 | 28.7 | 5.5 |
| `2^16` | 875 | 213 | 4.1 | 808 | 155 | 5.2 |
| `2^18` | 4,075 | 1,241 | 3.3 | 3,755 | 957 | 3.9 |
| `2^20` | 17,647 | 6,002 | **2.9** | 16,631 | 3,817 | 4.4 |

and `fft2` at `512 x 512` is 4,782 against 887, a ratio of 5.4.

**The honest summary is 3 to 5.5x behind, not "about 3x".** 2.9x is the
best cell in the table -- the complex `fft` at the largest size, where the
launch count is amortized over the most work -- and the real transforms
sit nearer 4-5x because `rfft` pays a pack/unpack pass that `pocketfft`
folds into its own butterflies. Before the fused engine the same
comparison was 14x, so the launch count was most of the old gap and is
not most of what is left. What is left is that one radix-4 launch still
writes its result to memory and reads it back, where `pocketfft` keeps a
cache-sized block in registers across every stage; a six-stage fused block
at the *top* of the transform as well as the bottom is the shape that
closes it, and it is not written.

**Filters and spectra, `n = 2^20`** (µs per call, best of two runs each,
same machine and session):

| op | numax | SciPy | numax / SciPy | was |
|---|---|---|---|---|
| `lfilter`, 32-tap FIR | 10,649 | 7,926 | 0.74 | 0.08 |
| `filtfilt`, Butterworth order 4 | 12,396 | 14,870 | **1.20** | 0.44 |
| `medfilt`, kernel 5 | 2,371 | 4,870 | **2.05** | 2.0 |
| `savgol_filter`, window 11 / order 3 | 2,401 | 4,951 | **2.06** | 1.9 |
| `welch`, `nperseg = 256` | 9,480 | 84,035 | **8.9** | 12.4 |

The two recurrences are the rows that moved. `lfilter` was a `Float64`
host loop over four full-length `List`s and 12x behind SciPy's C; a
`Scalar[dtype]` loop over the tensor's own mapped buffer is **9.3x
faster** and now 1.35x behind, which meets the acceptance target of 2x.
`filtfilt` runs its backward pass in place over the extended buffer
instead of materializing a reversed copy and is now **ahead** of SciPy.
The recurrence itself stays host-side and the module docstring says why:
a first-order recurrence has no parallel form that is worth its constant.

`welch` reads 8.9x rather than the 12.4x this table first published, and
the ratio moved because **SciPy got faster on this machine, not numax
slower** -- 84,035 µs here against the 83,839 the first table recorded,
while numax went 6,780 to 9,480. Both numax figures are `welch` through
one batched `rfft` over 8,191 segments; the difference is that the 6,780
was taken before the FFT engine was rewritten and on a machine whose state
is not recoverable. 8.9x is the number measured on a quiet machine with
both halves in one session, and it is the one to use.

**Interpolation** (µs per call, `n = 1024` knots, `m = 2^20` queries):

| op | numax | NumPy / SciPy | numax / SciPy |
|---|---|---|---|
| `interp` | 4,605 | 43,508 | **9.4** |
| `CubicSpline` evaluation | 5,105 | 19,763 | **3.9** |
| `CubicSpline` construction, `n = 1024` | 234 | 72.6 | 0.31 |
| `CubicSpline` construction, `n = 4096` | 428 | 142 | 0.33 |

Evaluation is the shape a `Tensor` tier exists for -- a vectorized
`searchsorted` and a gather, one launch each -- and is 4-9x ahead.
Construction is the not-a-knot tridiagonal system on the host, 3x behind
SciPy's `solve_banded`, at a cost that is a quarter of a millisecond and
independent of how many points are later evaluated.

**Statistics** (µs per call; `norm.cdf`, `histogram` and `quantile` at
`n = 2^24`, `cov`/`corrcoef` on `8 x 2^20`; best of two runs each, same
machine and session, load average 2.6 to 2.7):

| op | numax | NumPy / SciPy | numax / SciPy | was |
|---|---|---|---|---|
| `norm.cdf` | 34,392 (3.9 GB/s) | 217,048 (0.6 GB/s) | **6.3** | 5.4 |
| `histogram`, 64 bins | 70,012 | 75,181 | **1.07** | 1.05 |
| `quantile`, `q = 0.5` | 150,546 | 52,765 | 0.35 | 0.05 |
| `cov`, 8 variables | 4,133 | 13,502 | **3.27** | 0.11 |
| `corrcoef`, 8 variables | 4,012 | 13,557 | **3.38** | 0.11 |

`norm.cdf` is one `elementwise` through the tier-1 `erf` and beats
`scipy.stats` by 6x -- and is still at 3.9 GB/s on a machine whose memory
moves `~150`, so it is compute-bound on the `erf` polynomial rather than
bandwidth-bound: the same `elementwise` walk moves `medfilt` over `2^20`
points in 2.4 ms. `histogram` matches NumPy; both are host-side counts.

**`cov` is the largest single ratio this page records.** It was an
`O(rows^2 n)` `Float64` host loop at 124,783 µs and is now a Welford
`variance_axis` for the means, one `broadcast_op_axis` to center, and one
`inner` for the Gram matrix with the `1/(n - ddof)` scaling folded into
the matmul epilogue: **30x faster** and 3.3x ahead of NumPy, because the
cubic term is `linalg.matmul` and NumPy's `cov` is not a GEMM.
`corrcoef` adds one `elementwise` over the outer product of the
diagonal's square roots and costs nothing more.

**`quantile` is the row that improved most and still loses.** The host
sort of a `List[Float64]` of the whole tensor is gone -- it partitions at
the one or two indices the method needs, at `dtype` rather than widened --
which is **7.3x** off the old figure, from 21x behind NumPy to 2.85x. It
misses the acceptance target of 2x, and the reason is not the selection
any more: at `n = 2^24` the call still moves the whole 64 MB tensor to the
host before partitioning, and 64 MB at the `to_host` path's rate is most
of the 150 ms. The device route exists for the comptime-shaped median
(`top_k[largest=False]` at `k = n//2 + 1` is fully device-resident) and
does not cover the general `q`. That download is the ceiling, and closing
it is a device selection network, not a better partition.

### The core surface, measured

At `b0c0def` every NumPy-named routine over `Tensor` -- `exp(a)`, `a + b`,
`a * 2`, the comparisons, `sum` -- was a `to_host()`, a scalar `for` loop
and a rebuild, whatever the tensor's memory or the caller's target. 0.2
routes all of them through `numax.core._drive`, which picks a serial SIMD
loop, `max.algorithm.elementwise[target="cpu"]` or
`elementwise[target="gpu"]` from one `gpu: Bool` and one size threshold.
These are the numbers.

Harness `bench/bench_core_surface.mojo` (`pixi run bench-core-surface`)
against `bench/numpy/core_surface.py`
(`pixi run -e bench-python bench-numpy-core-surface`), the same hashed data
on `[-3, 3)` and the same byte count per row in both. **Apple M3 Pro**, 6
performance and 6 efficiency cores, `float32`, NumPy 2.5.2. Each figure is
the best of five consecutive runs for the 0.2 column and the best of three
for the other two: the four elementwise rows allocate their destination
per call the way a caller's would, and that allocation occasionally hits a
slow path in the CPU allocator, which puts a 10-30x outlier in one run out
of five at `n <= 2^14` and leaves the rows that allocate nothing (the
crossover table below) reproducible to 1%. The `uptime` figure read 2.0 to
5.8 before each run, which is the decay tail of the run before it;
`ps -Ao pid,%cpu,comm` between runs showed nothing above 1% of one core.

**At `n = 2^24`** (µs per call; `B/elem` is the bytes each row moves per
element, so the GB/s columns are comparable only within a row):

| op | B/elem | `b0c0def` µs | 0.2 µs | 0.2 GB/s | speedup | NumPy µs | numax / NumPy |
|---|---|---|---|---|---|---|---|
| `exp(a)` | 8 | 55,745 | 1,624 | 82.6 | **34.3x** | 25,153 | **15.5** |
| `a + b` | 12 | 73,530 | 2,153 | 93.5 | **34.2x** | 5,271 | **2.4** |
| `a * 2` | 8 | 53,732 | 1,580 | 85.0 | **34.0x** | 4,641 | **2.9** |
| `greater(a, zeros)` | 9 | 63,940 | 1,397 | 108.1 | **45.8x** | 4,875 | **3.5** |
| `sum(a)` | 4 | 19,698 | 567 | 118.3 | **34.7x** | 2,000 | **3.5** |

The host walk was moving 2.4-3.4 GB/s at every size above `2^14` -- one
element per iteration, one round trip per call -- and the routed surface
moves 83-118, against a machine whose memory tops out near 150. `sum` at
118 GB/s is 79% of that. The acceptance question this table was built to
answer ("only useful for small tensors") is answered in the last column:
at `2^24` numax is ahead of NumPy on all five, and `greater` is ahead
while moving 9 bytes per element to NumPy's 5 -- NumPy's own `a > 0`
spelling, which broadcasts a scalar instead of naming a zero tensor, is
3,903 µs, still 2.8x the routed comparison.

**Do not read that last column as a kernel comparison.** Most of it is
core count: `elementwise[target="cpu"]` runs on all twelve, NumPy's
ufuncs are single-threaded. On a pure memory-bound add NumPy reaches 38.2
GB/s on one core where numax reaches 93.5 on twelve, so per core NumPy's
kernel is the better one and the ratio is a statement about the launch
policy, not about the arithmetic. The one row where numax's *serial*
kernel is genuinely faster is `exp`: the crossover table's serial walk
moves 21.3 GB/s through `std.math.exp`, four times NumPy's 5.3 for
`np.exp` at `float32`.

**At `n = 2^10`** the same five rows, where the policy deliberately does
*not* thread (µs per call):

| op | `b0c0def` | 0.2 | NumPy |
|---|---|---|---|
| `exp(a)` | 8.95 | 0.81 | 1.69 |
| `a + b` | 12.22 | 0.51 | 0.39 |
| `a * 2` | 8.81 | 0.51 | 0.51 |
| `greater(a, zeros)` | 11.60 | 2.79 | 0.58 |
| `sum(a)` | 3.47 | 3.56 | 0.51 |

Ten to twenty-four times faster than the host walk and within about 1.3x
of NumPy on the two arithmetic rows, which is the allocation and the
device gate. `sum` does not move at all at this size, because its
`b0c0def` spelling was already a MAX reduction rather than a host loop;
what 0.2 changed for it is the 2^24 row above. `greater` is the outlier
at 2.79 µs, and it is the one row whose five samples spanned 3.6x, so
treat it as "a few microseconds" rather than as a measurement.

**Where threading starts to pay, and why `_THREADED_FROM` did not move.**
The last table in the harness runs one `exp` body through
`numax.core.functional.map` (a serial SIMD walk) and `map_threaded` (the same
walk through `elementwise[target="cpu"]`) over two buffers the caller
already owns, so neither row pays for an allocation and both are
reproducible to 1%:

| `n` | `map`, serial SIMD µs | `map_threaded` µs | threaded / serial |
|---|---|---|---|
| `2^12` | 1.53 | 1.59 | 0.96 |
| `2^14` | 6.19 | 6.22 | 1.00 |
| `2^15` | 12.31 | 12.33 | 1.00 |
| `2^16` | 24.73 | 16.28 | **1.52** |
| `2^18` | 97.55 | 71.52 | 1.36 |
| `2^20` | 390.31 | 79.69 | **4.90** |
| `2^24` | 6,298.6 | 1,581.5 | 3.98 |

The serial walk is flat at 2.65 G elem/s (21.3 GB/s) at every size from
`2^12` up, so the ratio column is entirely what threading adds. It adds
nothing through `2^15` and 1.52x at `2^16`, which puts the crossover
inside a single doubling of `_THREADED_FROM`'s provisional `1 << 16`.
**The constant stays where it was**; this is the measurement that was
owed for it, not a change to it.

Two things in that table are worth naming rather than smoothing. The
`2^18` row is slower *per element* than `2^20` -- 3.7 G elem/s against
13.2 -- and it is not noise: it reproduces across all five runs to
within 1.3x, and the routed `exp(a)` dips at the same size, so it is
`elementwise`'s CPU grain policy rather than anything numax does. And
the jump from 1.00 to 1.52 between `2^15` and `2^16` is sharp enough
that no smoother threshold would fit it better.

At `2^24` the same three spellings read 6,299 µs for `map`, 1,582 for
`map_threaded` and 1,614 for `exp(a)`, so the NumPy-named call costs **2%**
over the primitive it is built on -- the device gate, the rank-1 flatten
and the destination allocation together.

**The same surface on Metal**, `pixi run bench-core-surface-gpu`, same M3
Pro, `float32`, best of three. Separate table and separate processor: no
row here may be compared with a row above. Both sync shapes are reported
because they differ by 5x at small sizes -- **per-call** synchronizes
inside the timed region, so it is one launch through completion, and
**amortized** enqueues ten launches and synchronizes once:

| op | `n` | µs/call | GB/s | µs amortized | GB/s |
|---|---|---|---|---|---|
| `exp(a)` | `2^10` | 125.8 | 0.07 | 24.2 | 0.34 |
| `a + b` | `2^10` | 120.4 | 0.10 | 24.0 | 0.51 |
| `a * 2` | `2^10` | 119.5 | 0.07 | 23.9 | 0.34 |
| `greater(a, zeros)` | `2^10` | 114.8 | 0.08 | 24.0 | 0.38 |
| `sum(a)` | `2^10` | 302.0 | 0.01 | 290.9 | 0.01 |
| `exp(a)` | `2^20` | 289.0 | 29.0 | 138.2 | 60.7 |
| `a + b` | `2^20` | 345.7 | 36.4 | 149.4 | 84.2 |
| `a * 2` | `2^20` | 300.9 | 27.9 | 134.7 | 62.3 |
| `greater(a, zeros)` | `2^20` | 221.1 | 42.7 | 88.7 | 106.4 |
| `sum(a)` | `2^20` | 348.5 | 12.0 | 332.5 | 12.6 |
| `exp(a)` | `2^24` | 2,674 | 50.2 | 2,106 | 63.7 |
| `a + b` | `2^24` | 3,284 | 61.3 | 2,204 | 91.4 |
| `a * 2` | `2^24` | 2,672 | 50.2 | 2,087 | 64.3 |
| `greater(a, zeros)` | `2^24` | 1,911 | 79.0 | 1,387 | 108.9 |
| `sum(a)` | `2^24` | 1,017 | 66.0 | 1,033 | 65.0 |

Below about `2^16` the table is launch latency and nothing else: every
elementwise row costs the same 115-126 µs per call and the same 24 µs
amortized whatever `n` is, because the work is far under one dispatch.
`sum` is the exception that names itself -- it ends in a one-element
`to_host`, which orders against the launch whatever the caller does, so
its two columns are the same measurement twice.

The reading to take from the `2^24` rows is **not** that the GPU is
faster. On an M3 Pro the two processors share one memory controller, so a
memory-bound elementwise kernel reaches 64-109 GB/s amortized on the
device against 83-118 GB/s threaded on the CPU, and the CPU is ahead on
four rows of five. What the device path is for is that the data does not
move: a tensor built on a `DeviceContext` and operated on with `gpu=True`
never round-trips, which at `b0c0def` it did on every single call.

### The ceiling row is not the ceiling a blocked factorization can reach

Every table above opens with `linalg.matmul` at `n x n x n` and invites
reading the gap to it as the panel's cost. That overstates the panel,
because a blocked factorization never issues a square GEMM: its trailing
update is rank-`block`. Measured through Accelerate on the M3 Pro, at
`n = 1024`:

| GEMM shape | GFLOP/s |
|---|---|
| `1024 x 1024 x 1024` -- the ceiling row as written | 1,355 |
| `1024 x 128 x 1024` | 668 |
| `1024 x 64 x 1024` | 470 |
| `1024 x 32 x 1024` -- `cholesky`'s default block | 248 |
| `1024 x 16 x 1024` -- `lu_factor`'s and `qr_factor`'s | 149 |

So a `block = 32` factorization gives up 5.4x against the advertised
ceiling before its panel costs anything, and a `block = 16` one 9x. The
same effect is worse on Metal, where rank-16 measures 168 GFLOP/s against
the square 2,394.

This sharpens the panel diagnosis rather than replacing it. The block
sweep finds its optimum at a *small* block even though each doubling of
`block` buys roughly 1.7x on the GEMM, which means the panel term has to
be steeper than a reading of the square ceiling alone would suggest. But
"reaches 12% of the ceiling" is not a claim the square row can support,
and the honest denominator for `cholesky` at `block = 32` is 248, not
1,355.

### Linux x86_64 and NVIDIA A10G, re-run for 0.3

One session on one machine: AMD EPYC 7R32 (64 vCPU, AVX2), NVIDIA A10G
(sm_86, 600 GB/s spec), CUDA 12.8 toolkit with a 580 driver, Mojo 1.1,
`max-core` 26.6, at `31138ba`. `float32` throughout, because MAX's `matmul`
does not compile for GPU at `float64`. CPU and GPU tables are separate, and
none of this touches the M3 Pro sections above.

Every `pixi run bench-*` task ran clean except `bench-cupy-linalg`, which
fails here with `CUBLAS_STATUS_INVALID_VALUE` from `cupy-cuda12x` on a CUDA 13
driver; the CuPy linalg column elsewhere on this page is from the earlier
session. PyTorch 2.13 (`cu130`), CuPy 14.2, NumPy 2.5.2, SciPy 1.18.1 with
OpenBLAS, and `thermite` 0.2 (`X86V3`) are the baselines.

**Dense linalg, CPU, GFLOP/s** (numax at the block each bench picks; SciPy is
LAPACK on OpenBLAS):

| `n` | `cholesky` numax / SciPy | `lu_factor` | `solve` | `qr_factor` |
|---|---|---|---|---|
| 1024 | 17.3 / 52.3 | 17.0 / 46.1 | 15.7 / 46.1 | 4.0 / 15.5 |
| 4096 | 65.8 / 409.3 | 79.3 / 49.5 | 66.4 / 122.1 | 17.3 / 59.5 |

`lu_factor` at `n = 4096` is 1.6x SciPy's, because OpenBLAS's `getrf` falls
to 49.5 there while numax keeps climbing. The `matmul` ceiling is 922 against
1,054 at `n = 1024` and 1,452 against 1,921 at 4096.

**Spectral, CPU, `n = 1024`, GFLOP/s** (numax / SciPy): `eigvalsh` 6.0 / 29.5,
`eigh` 10.8 / 63.8, `svdvals` 7.7 / 18.0, `svd` 12.3 / 73.5, `eigvals`
18.8 / 47.1, `schur` 36.5 / 108.5: ratios of 0.20, 0.17, 0.43, 0.17, 0.40 and
0.34.

**Dense linalg, A10G, GFLOP/s** (numax / PyTorch with cuSOLVER, TF32 off):

| `n` | `matmul` ceiling | `cholesky` | `lu_factor` | `solve` | `qr_factor` |
|---|---|---|---|---|---|
| 1024 | 21,848 / 14,924 | 50.6 / 598 | 44.6 / 282 | 39.3 / 257 | 17.3 / 269 |
| 2048 | 23,668 / 20,294 | 168.6 / 2,208 | 107.0 / 956 | 98.7 / 890 | n/a / 824 |

The ceiling is the claim and the factorizations are the gap, as on Metal:
MAX's GEMM is 1.1-1.5x cuBLAS's FP32 path, and the panels around it reach 0.06
to 0.16 of cuSOLVER. `solve_sylvester` takes 78.9 ms at `n = 128` and 279.6
ms at 256, against 25.9 and 62.0 ms for the two `schur` calls it is built
from.

**BLAS-1, GB/s at 2^26** (numax / baseline): CPU `dot` 110.8 / 28.5, `nrm2`
108.8 / 13.5, `asum` 106.4 / 116.2, `axpy` 86.2 / 104.4 against SciPy's
OpenBLAS; A10G `dot` 299 / 505, `nrm2` 168 / 493, `asum` 168 / 161, `axpy`
444 / 475 against PyTorch. The CPU `dot` and `nrm2` still win by the threading
argument made above; the device `dot` and `nrm2` trail PyTorch.

**The Gaussian sweep, `float32`, 2^26 elements, M elem/s:**

| Path | numax | baseline |
|---|---|---|
| CPU `map` (1 thread) | 1,418 | NumPy 314, `thermite` 1,334, `torch.compile` 1,813, torch eager 404 |
| CPU `map_threaded` | 8,298 | |
| A10G, per-call sync | 60,939 | CuPy kernel 60,275, `torch.compile` 53,734, torch eager 19,801 |
| A10G, amortized sync | 61,519 | CuPy kernel 61,037, `torch.compile` 56,199, torch eager 19,921 |

`bench-roofline` puts the identity copy at 489.3 GB/s and the Gaussian at
488.7, so the `exp` is free and the kernel is at 81% of the card's spec.
Thread coarsening is again no gain (`width = 1` fastest or tied at every
`block_dim`), and `block_dim = 1024` is 1.8% ahead of 256. Fusion
(`bench-fusion`) is 1.39-1.66x on the threaded CPU path and 2.0x on the
device. `map_threaded` is 1.2x the serial walk at 65,536 and 3.2-6.3x from
262,144 up, with the denormal flush documented on it (the 1.2e-38
difference).

**Other CPU surfaces against NumPy and SciPy** (numax / baseline, lower is
faster):

| Surface | numax | baseline |
|---|---|---|
| `interp`, 1024 knots, 2^20 queries | 3.07 ms | 48.2 ms |
| `CubicSpline` evaluation, same | 2.56 ms | 43.5 ms |
| `norm.cdf`, 2^24 | 10.0 ms | 485.8 ms |
| `cov`, 8 x 2^20 | 6.0 ms | 26.7 ms |
| `welch`, 2^20 | 33.7 ms | 249.4 ms |
| `medfilt`, 2^20 | 1.02 ms | 9.34 ms |
| `savgol_filter`, 2^20 | 3.2 ms | 16.5 ms |
| `lfilter` fir32 / `filtfilt` butter4, 2^20 | 18.9 / 15.9 ms | 13.7 / 13.4 ms |
| `histogram`, 2^24 | 159 ms | 122 ms |
| `quantile`, 2^24 | 316 ms | 102 ms |
| `fft` / `rfft`, 2^20 | 60.9 / 61.9 ms | 20.9 / 7.5 ms |
| `fft2`, 512 x 512 | 16.8 ms | 1.4 ms |
| `fftconvolve`, 4096 x 8 | 0.94 ms | 0.12 ms |
| `convolve`, 4096 x 8 | 35 us | 13 us |

The first six rows are the same wins the M3 Pro section reports. The last
seven are not: on this x86 host the FFT is a third of pocketfft at best and
the real transforms an eighth, and everything built on it inherits that. They
are measured gaps with no fix in 0.3.

**One regression found and avoided in this pass.** Making the blocked
factorizations' wide loads and stores safe on CUDA (the TileTensor
alignment defect in `.cursor/upstream-repros/max-feedback.md` 3.12)
by forcing element alignment cost 20% on the A10G Cholesky, because the
scalarized loads defeat the vectorized trailing update. The shipped fix
checks the address at run time and takes the wide path whenever it is
aligned, which restores the speed and leaves the CPU numbers unchanged.

**What the A10G changes about reading a device result.** Two behaviors of
the CUDA path are not Metal's, and both are logged upstream with standalone
repros (`max-feedback.md` 3.12 and 3.13). `float32` `sin` is
`sin.approx.ftz.f32`, so `sin(1e-10)` is exactly 0 and `cos` carries about
1.1e-6 of absolute error; `firwin`'s center tap and `lgamma`'s reflection
side were rewritten to avoid the two shapes that break (`quantum_well.mojo`'s
GPU/CPU gap is 1.4e-5 on CUDA where it is bit-identical on Metal). And
`float64` `matmul` does not compile for a device at the 26.6 pin, so every
routine that routes through it is `float32`-only there. The spectral routines
are checked on the A10G by `tests/gpu/` and are not benchmarked on it.

### What is not measured

**ROCm is not measured anywhere on this page.** It is reached the same way
Metal and CUDA are -- numax passes `target="gpu"` and `linalg.matmul`
dispatches Apple simdgroup, CDNA or RDNA underneath, with no
per-architecture code anywhere in numax -- so the *coverage* is inherited
from MAX's dispatch. That is a statement about what compiles and runs, not
about what it costs, and nothing here should be read as an AMD number.

**There is no Metal spectral table yet.** Through 0.2 the device path was
wrong, and the diagnosis below is kept as the record of what the by-value
capture in the panel kernels fixed; the path now matches the host at
`float32`, and the table waits on a measurement. Measured
against the host path on the same matrices: `eigvalsh[gpu=True]` at
`n = 8` differs from `eigvalsh[gpu=False]` by 6.3 in an eigenvalue and
leaves a trace gap of 3.1 where the host path leaves 5e-6; at `n = 128`
the gap is 90. `svdvals[gpu=True]` reports a Frobenius identity off by
1e22 and `svd[gpu=True]` raises rather than converging. Narrowed one step,
`sytrd[gpu=True]` already disagrees with the host band at **`n = 4`**, and
it disagrees at `block = 1` -- the unblocked algorithm -- so the fault is
older than the `latrd` panel and is not the blocking.

Nothing in numax, its tests, its examples or its benches called that
spelling, which is why it survived: `examples-gpu-build` compiles no
spectral device kernel and CI has no GPU. `tests/gpu/` is what now
closes that hole: an untested device path is a test that does not exist
yet, rather than a guard. The harness rows for the table
were written and are what found this, and they are not committed, because
a benchmark that times a wrong answer publishes a number worse than none.
They belong in the commit that fixes the device path, where they are the
proof it is fixed. The factorization half of `bench-linalg-gpu` is
unaffected -- `cholesky[gpu=True]` at `n = 256` has a residual of 6e-5 --
so the upload path and the GEMM routing are fine and the fault is inside
the reduction.

Metal *is* measured now, in the M3 Pro section above; it was not before,
and the reason was partly that neither harness could reach it.
`bench-linalg-gpu` failed to build on Metal at all -- the factorization
and BLAS-1 halves together exceeded what Apple's compiler will put in one
metallib -- and the PyTorch linalg baseline was CUDA-only in four places.
Both are fixed, and BLAS-1 is now `bench-blas1-gpu`, its own file for that
reason.

## MAX 26.8 / Mojo 1.3.0 measurements (Linux x86_64 + NVIDIA B200)

Measured after porting to `max-core ==26.8` / `mojo 1.3.0` on a Linux x86_64
host with an NVIDIA B200 (SM100, 183 GiB HBM3e). CPU and GPU numbers are
reported in separate tables.

### CPU (Linux x86_64, `float32`)

| Benchmark | Size | Before | After | Speedup | Notes |
|---|---:|---:|---:|---:|---|
| `histogram` (`bins=64`) | 16,777,216 | 119.5 ms | 13.3 ms | 9.0x | Zero-copy `parallelize` with thread-private bin counts (`error = 0.0`) |
| `quantile` (`q=0.5`) | 16,777,216 | 131.9 ms | 54.4 ms | 2.4x | Pointer-based Floyd-Rivest SELECT + symmetric Hoare partition |
| `rfft` | 262,144 | 7.89 ms | 3.66 ms | 2.2x | Half-length (`n // 2`) complex FFT + unpack |
| `irfft` | 262,144 | 7.42 ms | 3.73 ms | 2.0x | Half-length (`n // 2`) inverse complex FFT + pack/unpack |
| `rfft` | 1,048,576 | 42.04 ms | 19.10 ms | 2.2x | Half-length (`n // 2`) complex FFT + unpack |
| `irfft` | 1,048,576 | 40.52 ms | 18.53 ms | 2.2x | Half-length (`n // 2`) inverse complex FFT + pack/unpack |

### GPU (NVIDIA B200 / SM100, `float32`)

| Benchmark | Size | Before | After | Speedup | Effective BW |
|---|---:|---:|---:|---:|---:|
| `dot` | 16,777,216 | 604.4 us | 64.9 us | 9.3x | 2,068 GB/s |
| `nrm2` | 16,777,216 | 249.5 us | 49.6 us | 5.0x | 1,354 GB/s |
| `asum` | 16,777,216 | 249.5 us | 49.5 us | 5.0x | 1,355 GB/s |
| `dot` | 67,108,864 | 2,943.5 us | 138.1 us | 21.3x | 3,888 GB/s |
| `nrm2` | 67,108,864 | 2,428.8 us | 115.2 us | 21.1x | 2,329 GB/s |
| `asum` | 67,108,864 | 2,436.3 us | 115.2 us | 21.1x | 2,330 GB/s |

The B200 BLAS-1 speedup comes from splitting `reduce_all[gpu=True]` (`n >=
65536`) into 512 parallel CTAs via `rowwise.launch[axis=1]` followed by a
512-element final reduction, rather than a single-CTA `axis=0` launch that
left 147 of 148 SMs idle. The count has since gone to 2,048; the tables below
have the newer times.

### Elements per device thread

`map` takes `width=` at the launch. Everything numax launches itself, the
operators and ufuncs over `Tensor`, reads one build-time define instead:

```bash
mojo build -D NUMAX_GPU_LANES=8 -I . program.mojo
```

B200, `float32`, microseconds per call over ten queued calls, best of 30:

| Operation | Size | 1 lane (default) | 4 lanes | 8 lanes |
|---|---:|---:|---:|---:|
| `a + b` | 65,536 | 5.5 | 5.4 | 5.5 |
| `a + b` | 1,048,576 | 11.4 | 5.5 | 5.3 |
| `a + b` | 16,777,219 | 85.7 | 38.7 | 31.3 |
| `a + b` | 67,108,864 | 119.5 | 117.1 | 115.8 |
| `exp(a)` | 1,048,576 | 11.2 | 5.6 | 5.5 |
| `exp(a)` | 16,777,219 | 85.5 | 38.5 | 22.2 |
| `exp(a)` | 67,108,864 | 96.1 | 88.0 | 79.1 |

`pixi run tests-gpu-lanes` runs the device suite at 8. The define has been
measured on this card only.

### Derivatives traced at compile time

`grad`, `hvp`, `hessian` and `jacobian` against the same calls before they
were traced, when they ran at `Gradient`. The objective is the
`n`-dimensional Rosenbrock function; the Jacobian is of `2n` residuals
`exp(c x_i) x_j`. `float64`, nanoseconds per call, one core of the Xeon,
best of 30:

| `n` | `grad` | `hvp` | `hessian` | `jacobian` |
|---:|---:|---:|---:|---:|
| 2 | 14.9 → 1.2 | 64 → 1.6 | 130 → 2.6 | 69 → 10.5 |
| 4 | 271 → 3.3 | 372 → 4.1 | 1,557 → 8.8 | 235 → 19.0 |
| 8 | 634 → 7.9 | 1,888 → 8.6 | 13,933 → 7.5 | 553 → 39.4 |
| 16 | 3,438 → 22.7 | falls back | falls back | 3,007 → 94.1 |
| 24 | 6,487 → 24.3 | falls back | falls back | 3,760 → 175 |

"Falls back" is a derivative of more than 512 operations, which still runs
at `Gradient` and costs what it did. The limit is there for the compiler:
a traced gradient adds about 1 second to a build at 220 operations and 2
seconds at 460.

The same `grad` inside a device kernel, over 16,777,216 points on the B200
at `float32`, microseconds per launch:

| `n` | at `Gradient` | traced |
|---:|---:|---:|
| 2 | 154 | 86 |
| 4 | 5,004 | 192 |
| 8 | 22,032 | 2,775 |
| 16 | 95,896 | 7,387 |

With one input there is nothing to gain: over 23 special functions, tracing
ran at 0.55x to 1.3x the speed of `Dual`, mostly below 1x, so `deriv` and `map_deriv`
stay on `Dual`.

## From 0.4 to 0.5

Both versions were built with the same toolchain (`mojo 1.3`, `max-core 26.8`)
and run on the same day on an otherwise idle machine, each through its own
copy of the benches. Milliseconds per call at `float32`; every bench averages
over repeated calls.

`matmul` is MAX's in both versions, so its rows show the noise: up to 1.6x on
small host sizes and 1.1x on the device. Smaller differences than that mean
nothing.

### CPU, Xeon Platinum 8559C

| Operation | `n` | 0.4 | 0.5 | Speedup | SciPy 1.18 (OpenBLAS) |
|---|---:|---:|---:|---:|---:|
| `matmul` (MAX in both) | 1,024 | 1.44 | 1.17 | 1.2x | 1.40 |
| `cholesky` | 256 | 3.93 | 0.55 | 7.1x | **0.36** |
| `cholesky` | 1,024 | 23.1 | 10.6 | 2.2x | **3.5** |
| `cholesky` | 4,096 | 282 | 288 | 1.0x | **37.7** |
| `lu_factor` | 256 | 8.23 | 0.87 | 9.4x | **0.29** |
| `lu_factor` | 1,024 | 54.4 | 30.5 | 1.8x | **17.6** |
| `lu_factor` | 4,096 | 415 | 297 | 1.4x | **260** |
| `solve` | 256 | 8.52 | 0.88 | 9.7x | **0.48** |
| `solve` | 1,024 | 55.4 | 30.4 | 1.8x | **19.3** |
| `qr_factor` | 512 | 9.85 | **10.4** | 0.95x | 13.1 |
| `qr_factor` | 1,024 | 96.5 | **39.3** | 2.5x | 62.5 |
| `qr_factor` | 4,096 | 1,821 | **451** | 4.0x | 1,166 |
| `eigh` | 1,024 | 942 | 209 | 4.5x | **111** |
| `svd` | 1,024 | 1,752 | 369 | 4.7x | **163** |
| `eigvals` | 1,024 | 344 | 218 | 1.6x | **127** |
| `fft2` | 512 x 512 | 2.99 | 1.33 | 2.2x | n/a |
| SpMV, 498,016 nonzeros | 99,856 | 0.627 | 0.068 | 9.2x | n/a |
| SpMM, `k = 16` | 99,856 | 0.819 | 0.218 | 3.7x | n/a |
| `cg`, 50 iterations | 99,856 | 84.1 | 10.3 | 8.2x | n/a |

`cholesky` gains nothing at 4,096, and LAPACK is 7.7x ahead there.

### GPU, NVIDIA B200

| Operation | `n` | 0.4 | 0.5 | Speedup |
|---|---:|---:|---:|---:|
| `matmul` (MAX in both) | 1,024 | 0.031 | 0.028 | 1.1x |
| `cholesky` | 1,024 | 2.80 | 1.97 | 1.4x |
| `cholesky` | 2,048 | 5.70 | 4.20 | 1.4x |
| `lu_factor` | 1,024 | 9.56 | 4.86 | 2.0x |
| `lu_factor` | 2,048 | 33.8 | 15.0 | 2.3x |
| `solve` | 2,048 | 36.9 | 18.2 | 2.0x |
| `qr_factor` | 1,024 | 13.4 | 7.66 | 1.8x |
| `nrm2` | 67,108,864 | 0.120 | 0.076 | 1.6x |
| `dot` | 67,108,864 | 0.141 | 0.110 | 1.3x |
| SpMV, 4,996,000 nonzeros | 1,000,000 | 0.0192 | 0.0076 | 2.5x |
| SpMM, `k = 16` | 1,000,000 | 0.560 | 0.140 | 4.0x |
| `cg`, 47 iterations | 1,000,000 | 38.3 | 5.85 | 6.5x |

`solve` and `qr_factor` were also wrong in 0.4 here, because their inner
products ran in TF32. The 0.5 times include the extra work that fixes it. On
matrices uniform on [-1, 1), with the check done on the host in `float64`:

| Check | `n` | 0.4 | 0.5 |
|---|---:|---:|---:|
| `solve`, largest entry of `Ax - b`, `b` in [-8, 8] | 1,024 | 9.0 | 0.0088 |
| `solve`, largest entry of `Ax - b`, `b` in [-8, 8] | 2,048 | 74 | 0.091 |
| `qr_factor`, largest entry of `Q^T Q - I` | 1,024 | 1.0e-3 | 2.0e-5 |

`cholesky` on the bench's diagonally dominant matrix is accurate to 1.4e-7 in
both. The residual column `bench-linalg-gpu` prints cannot show any of this,
because it multiplies the factors back together in TF32.

In the sparse rows 0.4 waited for the device inside each product and 0.5
queues it, so part of that gain is the wait.

## NVIDIA B200 (SM100) and Intel Xeon Platinum 8559C full baseline

Measured on the same machine: **Intel Xeon Platinum 8559C** (host) and
**NVIDIA B200 SM100** (183 GiB, 8 TB/s HBM3e, CUDA 13), `max-core 26.8`,
`mojo 1.3`, against **NumPy 2.5.2**, **SciPy**, **CuPy 14.2.0**, and
**PyTorch 2.13.0+cu130**. CPU and GPU tables are strictly separated.

### GPU — Elementwise Gaussian (`float32`, 67,108,864 elements, M elem/s)

| Implementation | Amortized (M elem/s) | Per-call (M elem/s) | Notes |
|---|---:|---:|---|
| **numax `map[width=8, block=1024]`** | **844,877** (6,759 GB/s) | **762,380** (6,099 GB/s) | 84.5% of 8 TB/s HBM3e peak |
| PyTorch `torch.compile` (Inductor) | 778,794 | 578,009 | JIT-fused CUDA kernel |
| numax `map[width=1]` (default) | 322,871 | 301,101 | 1 elem/thread |
| PyTorch eager | 277,051 | 251,884 | Unfused eager ops |
| CuPy raw `ElementwiseKernel` | 230,986 | 222,588 | Hand-written CUDA C |
| CuPy `@cupy.fuse()` | 230,952 | 221,736 | Fused CuPy kernel |
| CuPy eager | 77,229 | 75,974 | Unfused eager ops |

### GPU — BLAS-1 (`float32`, 67,108,864 elements, per-call)

| Kernel | numax | PyTorch | CuPy |
|---|---:|---:|---:|
| `axpy` | **6,356 GB/s (126.7 us)** | 6,253 GB/s (128.8 us) | 1,341 GB/s (600.7 us) |
| `asum` | **3,482 GB/s (77.1 us)** | 1,789 GB/s (150.0 us) | 756 GB/s (354.9 us) |
| `dot` | 4,850 GB/s (110.7 us) | **5,066 GB/s (106.0 us)** | 1,462 GB/s (367.2 us) |
| `nrm2` | 3,482 GB/s (77.1 us) | **4,532 GB/s (59.2 us)** | 753 GB/s (356.5 us) |

### GPU — Dense Linalg & `einsum` (`float32`, per-call)

| Operation | numax | CuPy 14.2 | PyTorch 2.13 |
|---|---:|---:|---:|
| `matmul` (`1024x1024`) | **0.031 ms (69.3 TFLOP/s, TF32*)** | 0.065 ms (32.8 TFLOP/s) | 0.078 ms (27.6 TFLOP/s, strict FP32*) |
| `matmul` (`2048x2048`) | **0.050 ms (341.0 TFLOP/s, TF32*)** | n/a | 0.351 ms (49.0 TFLOP/s, strict FP32*) |
| `einsum("ij,jk->ik", 1024^2)` | **0.017 ms (120 TFLOP/s, TF32*)** | 0.089 ms | 0.049 ms |
| `einsum("bij,bjk->bik", 16x256^2)` | 0.106 ms (5.09 TFLOP/s) | 0.084 ms | **0.024 ms** |
| `einsum("ij,kj->ik", 1024^2)` | 0.088 ms | n/a | n/a |
| `einsum("ij->ji", 1024^2)` | 0.078 ms | n/a | n/a |
| `cholesky` (`1024x1024`) | 1.98 ms (180.9 GFLOP/s) | 0.87 ms | **0.40 ms** |
| `cholesky` (`2048x2048`) | 4.20 ms (681.3 GFLOP/s) | n/a | **0.75 ms** |
| `lu_factor` (`1024x1024`) | 4.86 ms (147.2 GFLOP/s) | 2.45 ms | **2.33 ms** |
| `lu_factor` (`2048x2048`) | 14.97 ms (382.5 GFLOP/s) | n/a | **5.70 ms** |
| `qr_factor` (`1024x1024`) | 7.47 ms (191.6 GFLOP/s) | 4.89 ms | **4.84 ms** |

\* MAX's `linalg.matmul` defaults to `use_tf32=True` on NVIDIA tensor cores;
`bench/torch/linalg.py` sets `allow_tf32=False` (strict IEEE FP32). Both
modes are flagged so TF32 and strict FP32 numbers are never conflated.
TF32 costs digits: about 2.5e-4 relative error per product, against 1e-7.
numax's own factorizations and matrix functions do not inherit it, because
they multiply through a split that keeps `float32`'s precision.

The factorizations trail cuSOLVER by 1.5x (`qr_factor`) to 5.6x (`cholesky`
at 2048), and the gap is the panel kernels, which run on one thread block. A
per-kernel profile at `n = 1024` put 84% of an LU and 49% of a QR in the
panel, and another 46% of the QR in `larft`'s dot products. Four changes
followed. `V^T V` became a GEMM; the LU update gives neighboring threads
neighboring columns, so they share cache lines; the row swaps and the QR
updates issue several loads before waiting on any; and Cholesky's diagonal
block and triangle are read from threadgroup memory. Batching loads behind a
bounds check was slower than not batching, so the batches run only where they
are full.

On the host, `qr_factor` factors a dense copy of each panel and its default
`block` rose from 16 to 48: on the Xeon 8559C, best of ten, 114 ms to 54 ms at
`n = 1024` and 439 ms to 176 ms at 2048.

### GPU — Sparse Matrices & Krylov (`numax.sparse`, 2-D 5-point Laplacian, `float32`, per-call)

| Size (`n`, `nnz`) | numax SpMV | CuPy cuSPARSE SpMV | numax SpMM (`k=16`) | CuPy SpMM (`k=16`) | numax Device CG |
|---|---:|---:|---:|---:|---:|
| `n = 10,000`, `49,600 nnz` | **5.6 us** (93 GB/s) | 33.5 us | **5.5 us** | 49.0 us | 2.94 ms (51 it) |
| `n = 99,856`, `498,016 nnz` | **5.5 us** (950 GB/s) | 33.3 us | **12.1 us** | 53.4 us | 3.71 ms (50 it) |
| `n = 1,000,000`, `4,996,000 nnz` | **7.6 us** (6,867 GB/s) | 33.8 us | **140.5 us** | 272.6 us | 5.38 ms (47 it) |

The products are queued 200 at a time with one wait at the end; the CG time
is a whole solve, two waits an iteration. Before the products were batched by
nonzeros and the solvers updated their vectors in place, the last row read
19.7 us, 563.5 us and 32.10 ms.

### Spectral routines (`float32`, `n = 1024`, best of five, ms)

CPU is the Xeon 8559C, against SciPy 1.18 on the same machine:

| Routine | before | after | SciPy |
|---|---:|---:|---:|
| `eigh` | 516 | 263 | 176 |
| `svd` | 1,043 | 522 | 207 |
| `eigvals` | 494 | 427 | 352 |
| `eigvalsh` | 140 | 144 | 44 |
| `svdvals` | 202 | 182 | 106 |

GPU is the B200, before and after:

| Routine | before | after |
|---|---:|---:|
| `eigh` | 288 | 126 |
| `svd` | 402 | 286 |
| `eigvals` | 438 | 295 |
| `eigvalsh` | 66 | 66 |
| `svdvals` | 97 | 97 |

On the host, the plane rotations are applied straight to the vectors, each
worker carrying a batch over 32 columns in a dense copy. The dense copy
matters: at `n = 1024` a row is 4,096 bytes, so rows share cache sets, and
without it a rotation of four vectors took 190 ns. On the device, the panel's
dot products issue eight loads before waiting on one, and the reductions no
longer wait for the device once per column. `eigvalsh` and `svdvals` take the
two-stage reduction, which none of this touches.

### CPU — Intel Xeon Platinum 8559C (`float32`, host-only)

- **Elementwise Gaussian (67,108,864 elements)**: **numax `map_threaded`
  23,600 to 30,100 M elem/s (2.2 to 2.8 ms) over five runs** vs. PyTorch `torch.compile` 2,536 M elem/s
  (26.5 ms), PyTorch eager 802 M elem/s (83.7 ms), NumPy 492 M elem/s
  (136.3 ms) — **48 to 61x NumPy, 9 to 12x `torch.compile`**.
- **SIMD radix-4/radix-2 CPU FFT (net of input construction)**:
  - `n = 65,536`: numax `rfft` 293 us vs. SciPy `pocketfft` 172 us; `fft` 588 us vs. 311 us.
  - `n = 262,144`: **numax `rfft` 1,269 us vs. SciPy `pocketfft` 1,323 us (1.04x faster)**; `irfft` **1,208 us vs. 1,203 us (parity)**; `fft2` (`512x512`) 1,686 us vs. 1,042 us.
  - `n = 1,048,576`: numax `rfft` 8,517 us vs. `pocketfft` 6,954 us; `irfft` 7,884 us vs. 5,853 us.
- **CPU Sparse (2-D 5-point Laplacian)**:
  - `n = 99,856`, `498,016 nnz`: **numax SpMV 108 us vs. SciPy 250 us (2.3x faster)**; **numax SpMM (`k=16`) 281 us vs. SciPy 1,511.3 us (5.4x faster)**.
- **CPU `einsum`**: `einsum("ij,jk->ik", 1024^2)` **0.804 ms (2.67 TFLOP/s)**; `einsum("bij,bjk->bik", 16x256^2)` **0.731 ms (0.735 TFLOP/s)**.

## Bench tasks

```bash
pixi run bench          # CPU: numax.core.functional.map vs. a hand-rolled raw-SIMD loop
pixi run bench-gpu     # CPU vs. GPU (map[gpu=True]) across a size sweep
pixi run bench-roofline # GPU: how much memory bandwidth map[gpu=True] reaches
pixi run bench-elementwise # CPU: serial vs. threaded at six sizes
pixi run bench-fusion   # CPU + GPU: composing inside step vs. chaining maps
pixi run bench-matmul   # CPU: the Array tier's matmul vs. MAX's linalg.matmul
pixi run bench-linalg   # CPU: the Tensor tier vs. the linalg.matmul ceiling, spectral included
pixi run bench-signal   # CPU: convolve vs. fftconvolve crossover, filters, welch
pixi run bench-fft      # CPU: fft/rfft/irfft/fft2, us per call and the launch count
pixi run bench-interpolate # CPU: interp and CubicSpline, evaluation and construction
pixi run bench-stats    # CPU: norm.cdf, histogram, quantile, cov/corrcoef
pixi run bench-core-surface # CPU: exp, a + b, a * 2, comparison, sum, and map vs. the named call
pixi run bench-linalg-gpu # the factorizations on a device (CUDA/Metal)
pixi run bench-blas1-gpu # BLAS-1 on a device; separate, see the Metal note above
pixi run bench-solvers-gpu # solve_sylvester against its two schur calls, on a device
pixi run bench-sparse-gpu # CPU + GPU sparse SpMV, SpMM and device-resident CG
pixi run bench-einsum-gpu # CPU + GPU contraction-planned einsum
pixi run bench-core-surface-gpu # the same core surface on a device, both sync shapes
pixi run bench-numpy    # cross-language: NumPy, CPU
pixi run bench-mlx      # cross-language: MLX, CPU + GPU (macOS only)
pixi run bench-torch    # cross-language: PyTorch (eager + compile), CPU + GPU
pixi run bench-cupy     # cross-language: CuPy, GPU (Linux/CUDA only)
pixi run -e bench-python bench-scipy-linalg # linalg baseline: LAPACK (OpenBLAS or Accelerate), CPU
pixi run -e bench-python bench-scipy-signal # signal baseline: scipy.signal, CPU
pixi run -e bench-python bench-scipy-fft    # transform baseline: scipy.fft (pocketfft), CPU
pixi run -e bench-python bench-scipy-interpolate # interpolation baseline: numpy.interp, scipy CubicSpline
pixi run -e bench-python bench-scipy-stats  # statistics baseline: scipy.stats.norm, numpy histogram/quantile/cov
pixi run -e bench-python bench-numpy-core-surface # core-surface baseline: numpy exp/add/scale/compare/sum
pixi run -e bench-python bench-torch-linalg # linalg baseline: cuSOLVER on CUDA, MPS on Metal
pixi run -e bench-python bench-cupy-linalg  # linalg baseline: cuSOLVER, CUDA
pixi run bench-thermite # cross-language: Rust thermite, CPU (NEON/AVX2)
pixi run accuracy       # CPU: max error per function vs. checked-in mpmath refs
```

For methodology, how to run each, and the full results tables, see
[`bench/README.md`](../bench/README.md).
