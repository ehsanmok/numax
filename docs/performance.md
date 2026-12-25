---
title: Performance
section: Reference
order: 5
summary: νMAX against PyTorch, CuPy, NumPy and SciPy, by problem and by processor, including where it is slower.
---

# Performance

Each section is one problem, with one table per processor. CPU and GPU results
are never compared with each other. Everything is `float32` unless a table says
otherwise, and the best result in each row is bold.

## At a glance

How many times faster numax is than the best baseline measured. Below 1.0x,
numax is slower.

| Problem | NVIDIA B200 | Intel Xeon 8559C |
|---|---|---|
| [Elementwise kernels](#elementwise-kernels) | 1.3x per call, 1.1x queued (0.5x and 0.4x at the default width) | 9x to 12x |
| [Reductions and BLAS-1](#reductions-and-blas-1) | 0.8x to 1.9x | 22x to 25x |
| [Matrix products](#matrix-products) | 2.1x in TF32, 0.7x to 1.3x with `use_tf32=False`, 0.2x batched | 1.2x |
| [Factorizations and solves](#factorizations-and-solves) | 0.2x to 0.6x | 0.1x to 2.6x |
| [Eigenvalues and SVD](#eigenvalues-and-svd) | no baseline | 0.4x to 0.6x |
| [Sparse matrices](#sparse-matrices) | 1.9x to 8.9x | 0.7x to 7.0x |
| [Fourier transforms](#fourier-transforms) | not measured | 0.4x to 1.0x |
| [Signal processing](#signal-processing) | not measured | 0.3x to 10x, convolution 0.1x to 0.7x |
| [Interpolation](#interpolation) | not measured | 2.5x to 17x |
| [Statistics](#statistics) | not measured | 2x to 200x |

numax leads where the work is one pass over memory, a sparse product or a
threaded loop that NumPy runs on one core. It trails cuSOLVER on every
factorization, and SciPy on the FFT, the spectral routines and most
factorizations.

## Machines

| Processor | numax ran on | Baselines |
|---|---|---|
| NVIDIA B200 (8 TB/s) | 0.5, MAX 26.8 | PyTorch 2.13, CuPy 14.2 |
| Intel Xeon Platinum 8559C, 96 cores | 0.5, MAX 26.8 | SciPy 1.18, NumPy 2.5, PyTorch 2.13 |
| NVIDIA A10G (600 GB/s) | 0.3, MAX 26.6 | PyTorch 2.13, CuPy 14.2 |
| AMD EPYC 7R32, 64 vCPU | 0.3, MAX 26.6 | SciPy 1.18, NumPy 2.5, PyTorch 2.13 |
| Apple M3 Pro, GPU and CPU (150 GB/s) | 0.2, MAX 26.6 | PyTorch, MLX, SciPy on Accelerate |

The Xeon is a shared machine, and its threaded results move by up to 3x between
runs. The FFT rows are the median of five runs, and signal, interpolation and
statistics the mean of two.

The A10G, EPYC and M3 Pro results predate the work in 0.4 and 0.5. AMD GPUs
have not been measured.

"Per call" waits for the device after every call. "Queued" submits many calls
and waits once, which removes the launch latency.

## Elementwise kernels

`exp(-x²)` over 67,108,864 elements, in millions of elements per second. On a
GPU the kernel runs as fast as a plain copy, so memory bandwidth is the limit.

### Elementwise: NVIDIA

| B200 | Queued | Per call |
|---|---:|---:|
| numax, `map[width=8, block=1024]` | **844,877** | **762,380** |
| `torch.compile` | 778,794 | 578,009 |
| numax, default width of 1 | 322,871 | 301,101 |
| PyTorch eager | 277,051 | 251,884 |
| CuPy, hand-written kernel | 230,986 | 222,588 |
| CuPy eager | 77,229 | 75,974 |

The fastest row reaches 84.5% of the card's peak bandwidth. It is opt-in; see
[Tuning](#tuning).

| A10G | Queued | Per call |
|---|---:|---:|
| numax | **61,519** | **60,939** |
| CuPy, hand-written kernel | 61,037 | 60,275 |
| `torch.compile` | 56,199 | 53,734 |
| PyTorch eager | 19,921 | 19,801 |

### Elementwise: Apple GPU

| M3 Pro | Queued | Per call |
|---|---:|---:|
| numax | **15,755** | **14,465** |
| `torch.compile` | 14,380 | 13,831 |
| PyTorch eager | 4,809 | 4,807 |
| MLX | 3,860 | 4,866 |

### Elementwise: CPUs

| | Xeon 8559C | EPYC 7R32 | M3 Pro |
|---|---:|---:|---:|
| numax `map_threaded` | **23,600 to 30,100** | **8,298** | **9,026** |
| numax `map`, one thread | n/a | 1,418 | 2,347 |
| `torch.compile` | 2,536 | 1,813 | 4,046 |
| MLX | n/a | n/a | 1,954 |
| `thermite` (Rust SIMD) | n/a | 1,334 | 1,632 |
| NumPy | 492 | 314 | 493 |

Writing the kernel against `FloatLike` costs nothing measurable: `map` runs at
0.998x a hand-written SIMD loop. Chaining separate `map` calls costs 1.4x to 3x
over composing the same steps in one kernel.

## Reductions and BLAS-1

67,108,864 elements, GB/s.

### BLAS-1: NVIDIA

| B200 | numax | PyTorch | CuPy |
|---|---:|---:|---:|
| `axpy` | **6,356** | 6,253 | 1,341 |
| `asum` | **3,482** | 1,789 | 756 |
| `dot` | 4,850 | **5,066** | 1,462 |
| `nrm2` | 3,482 | **4,532** | 753 |

| A10G | numax | PyTorch |
|---|---:|---:|
| `axpy` | 444 | **475** |
| `asum` | **168** | 161 |
| `dot` | 299 | **505** |
| `nrm2` | 168 | **493** |

### BLAS-1: Apple GPU

| M3 Pro | numax | PyTorch (MPS) |
|---|---:|---:|
| `axpy` | 58.0 | **116.8** |
| `asum` | **106.2** | 39.0 |
| `dot` | 115.3 | **121.8** |
| `nrm2` | **106.2** | 4.3 |

### BLAS-1: CPUs

numax / SciPy:

| | Xeon 8559C | EPYC 7R32 | M3 Pro |
|---|---:|---:|---:|
| `axpy` | n/a | 86.2 / **104.4** | 91.5 / **109.6** |
| `asum` | n/a | 106.4 / **116.2** | **116.0** / 72.1 |
| `dot` | **552** / 21.8 | **110.8** / 28.5 | **113.8** / 102.3 |
| `nrm2` | **346** / 15.4 | **108.8** / 13.5 | **89.2** / 29.8 |

## Matrix products

The product is MAX's `linalg.matmul`, which numax calls. On NVIDIA it defaults
to TF32, which keeps about 10 bits of each `float32` input.
`use_tf32=False` recovers most of the lost digits, at three to six times the
cost.

### Matrix products: NVIDIA

| B200, ms | numax, TF32 | numax, `use_tf32=False` | PyTorch, full `float32` | CuPy |
|---|---:|---:|---:|---:|
| `matmul`, 1024 | **0.031** | 0.090 | 0.078 | 0.065 |
| `matmul`, 2048 | **0.050** | 0.275 | 0.351 | n/a |
| `einsum("ij,jk->ik")`, 1024 | **0.017** | n/a | 0.049 | 0.089 |
| `einsum("bij,bjk->bik")`, 16 of 256 | 0.106 | n/a | **0.024** | 0.084 |

Relative error against a `float64` product, for matrices with entries of both
signs:

| B200 | TF32 | `use_tf32=False` |
|---|---:|---:|
| `n = 64` | 2.6e-4 | 7.0e-7 |
| `n = 512` | 2.6e-4 | 5.3e-6 |
| `n = 2048` | 2.6e-4 | 2.1e-5 |

If every entry is positive the two are equally accurate past `n = 512`. Setting
`NVIDIA_TF32_OVERRIDE=0` in the environment turns TF32 off in the driver and
gives the same precision as the host. numax's `solve` and `qr_factor` never use
TF32 products.

On the A10G, `matmul` runs at 21,848 GFLOP/s for `n = 1024` and 23,668 for
2048, against 14,924 and 20,294 for PyTorch in full `float32`.

### Matrix products: Intel CPU

| Xeon 8559C, ms | numax | SciPy |
|---|---:|---:|
| `matmul`, 1024 | **1.17** | 1.40 |
| `einsum("ij,jk->ik")`, 1024 | 0.804 | n/a |
| `einsum("bij,bjk->bik")`, 16 of 256 | 0.731 | n/a |

## Factorizations and solves

numax's own blocked algorithms, with the bulk of the work in `matmul`. The
remaining gap to cuSOLVER and LAPACK is mostly the panel.

### Factorizations: NVIDIA

| B200, ms | `n` | numax | PyTorch | CuPy |
|---|---:|---:|---:|---:|
| `cholesky` | 1,024 | 1.97 | **0.40** | 0.87 |
| `cholesky` | 2,048 | 4.20 | **0.75** | n/a |
| `lu_factor` | 1,024 | 4.86 | **2.33** | 2.45 |
| `lu_factor` | 2,048 | 15.0 | **5.70** | n/a |
| `solve` | 1,024 | 6.41 | n/a | n/a |
| `solve` | 2,048 | 18.2 | n/a | n/a |
| `qr_factor` | 1,024 | 7.66 | **4.84** | 4.89 |

| A10G, GFLOP/s | `n` | numax | PyTorch |
|---|---:|---:|---:|
| `cholesky` | 1,024 | 50.6 | **598** |
| `cholesky` | 2,048 | 168.6 | **2,208** |
| `lu_factor` | 1,024 | 44.6 | **282** |
| `lu_factor` | 2,048 | 107.0 | **956** |
| `solve` | 1,024 | 39.3 | **257** |
| `solve` | 2,048 | 98.7 | **890** |
| `qr_factor` | 1,024 | 17.3 | **269** |

### Factorizations: Apple GPU

| M3 Pro, GFLOP/s | `n` | numax | PyTorch (MPS) |
|---|---:|---:|---:|
| `cholesky` | 1,024 | 50.3 | **111.0** |
| `cholesky` | 2,048 | 159.9 | **307.6** |
| `lu_factor` | 1,024 | **55.6** | 53.5 |
| `lu_factor` | 2,048 | 151.1 | **179.3** |
| `solve` | 1,024 | **42.6** | 19.0 |
| `solve` | 2,048 | **127.8** | 48.9 |

### Factorizations: Intel CPU

Xeon 8559C, ms, numax / SciPy:

| `n` | `cholesky` | `lu_factor` | `solve` | `qr_factor` |
|---:|---:|---:|---:|---:|
| 256 | 0.55 / **0.36** | 0.87 / **0.29** | 0.88 / **0.48** | **1.75** / 3.78 |
| 1,024 | 10.6 / **3.48** | 30.5 / **17.6** | 30.4 / **19.3** | **39.3** / 62.5 |
| 2,048 | 49.3 / **14.0** | 91.3 / **90.1** | **94.7** / 97.3 | **131** / 261 |
| 4,096 | 288 / **37.7** | 297 / **260** | **302** / 317 | **451** / 1,166 |

### Factorizations: AMD and Apple CPUs

GFLOP/s, numax / SciPy:

| | `n` | `cholesky` | `lu_factor` | `solve` | `qr_factor` |
|---|---:|---:|---:|---:|---:|
| EPYC 7R32 | 1,024 | 17.3 / **52.3** | 17.0 / **46.1** | 15.7 / **46.1** | 4.0 / **15.5** |
| EPYC 7R32 | 4,096 | 65.8 / **409.3** | **79.3** / 49.5 | 66.4 / **122.1** | 17.3 / **59.5** |
| M3 Pro | 1,024 | 81.1 / **356.8** | 84.4 / **263.0** | 86.2 / **160.9** | 35.9 / **54.1** |
| M3 Pro | 4,096 | 140.2 / **339.7** | 137.5 / **331.6** | 130.4 / **261.6** | 58.3 / **84.8** |

A blocked factorization cannot run at the speed of a square `matmul`, because
its update multiplies by a thin block. Through Accelerate on the M3 Pro, a
`1024 x k x 1024` product runs at:

| `k` | 1,024 | 128 | 64 | 32 | 16 |
|---|---:|---:|---:|---:|---:|
| GFLOP/s | 1,355 | 668 | 470 | 248 | 149 |

## Eigenvalues and SVD

`n = 1024`, ms. The band iterations run on the host even with `gpu=True`.

### Spectral: NVIDIA

| B200 | `eigh` | `svd` | `eigvals` | `eigvalsh` | `svdvals` |
|---|---:|---:|---:|---:|---:|
| numax | 126 | 286 | 295 | 66 | 97 |

### Spectral: CPUs

numax / SciPy:

| | Xeon 8559C | M3 Pro |
|---|---:|---:|
| `eigh` | 209 / **111** | 199 / **88.8** |
| `svd` | 369 / **163** | 1,583 / **89.1** |
| `eigvals` | 218 / **127** | 203 / **142.4** |
| `eigvalsh` | 113 / **41** | 94 / **39.0** |
| `svdvals` | 173 / **106** | 151 / **51.2** |
| `schur` | 261 / n/a | 351 / **158.9** |

On the EPYC 7R32 numax ran at 0.17x to 0.43x of SciPy's speed.

## Sparse matrices

A 2-D five-point Laplacian. SpMM multiplies by 16 vectors, and `cg` is a whole
solve of 47 to 51 iterations.

### Sparse: NVIDIA

| B200, rows | SpMV | CuPy | SpMM | CuPy | `cg` |
|---:|---:|---:|---:|---:|---:|
| 10,000 | **5.6 µs** | 33.5 µs | **5.5 µs** | 49.0 µs | 2.94 ms |
| 99,856 | **5.5 µs** | 33.3 µs | **12.1 µs** | 53.4 µs | 3.71 ms |
| 1,000,000 | **7.6 µs** | 33.8 µs | **140.5 µs** | 272.6 µs | 5.38 ms |

### Sparse: Intel CPU

| Xeon 8559C, rows | SpMV | SciPy | SpMM | SciPy | `cg` |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 38.7 µs | **25.3 µs** | **70.0 µs** | 144 µs | 2.08 ms |
| 99,856 | **68.5 µs** | 244 µs | **218 µs** | 1,519 µs | 10.3 ms |

## Fourier transforms

µs, numax / SciPy (pocketfft).

### FFT: Intel CPU

| Xeon 8559C, `n` | `fft` | `rfft` | `irfft` |
|---:|---:|---:|---:|
| 65,536 | 531 / **318** | 362 / **175** | 473 / **185** |
| 262,144 | 3,425 / **3,081** | 1,551 / **1,371** | 1,590 / **1,295** |
| 1,048,576 | 17,344 / **12,487** | 10,045 / **7,050** | 10,032 / **5,966** |

`fft2` at 512 x 512 takes 1,096 in both.

### FFT: AMD and Apple CPUs

| | EPYC 7R32 | M3 Pro |
|---|---:|---:|
| `fft`, 1,048,576 | 60,900 / **20,900** | 17,647 / **6,002** |
| `rfft`, 1,048,576 | 61,900 / **7,500** | 16,631 / **3,817** |
| `fft2`, 512 x 512 | 16,800 / **1,400** | 4,782 / **887** |

## Signal processing

1,048,576 samples, ms, numax / SciPy:

| | Xeon 8559C | EPYC 7R32 | M3 Pro |
|---|---:|---:|---:|
| `welch`, segments of 256 | **12.5** / 116 | **33.7** / 249 | **9.48** / 84.0 |
| `medfilt`, 5 | **0.62** / 6.54 | **1.02** / 9.34 | **2.37** / 4.87 |
| `savgol_filter`, 11 | **1.09** / 9.03 | **3.2** / 16.5 | **2.40** / 4.95 |
| `filtfilt`, `butter` order 4 | 10.5 / **8.94** | 15.9 / **13.4** | **12.4** / 14.9 |
| `lfilter`, 32 taps | 18.7 / **6.34** | 18.9 / **13.7** | 10.6 / **7.93** |

`convolve` is direct and `fftconvolve` goes through the FFT. On the Xeon, µs:

| Signal | Kernel | `convolve` | `fftconvolve` | SciPy, faster of the two |
|---:|---:|---:|---:|---:|
| 4,096 | 32 | 78 | 332 | **25** |
| 4,096 | 128 | 380 | 347 | **38** |
| 4,096 | 512 | 2,149 | 361 | **74** |
| 65,536 | 32 | 504 | 2,845 | **348** |
| 65,536 | 128 | 2,176 | 3,053 | **555** |
| 65,536 | 512 | 11,041 | 3,124 | **1,261** |

`fftconvolve` overtakes `convolve` between 32 and 128 taps for a signal of
4,096, and between 128 and 512 for one of 65,536.

## Interpolation

1,024 knots and 1,048,576 queries, ms, numax / SciPy:

| | Xeon 8559C | EPYC 7R32 | M3 Pro |
|---|---:|---:|---:|
| `interp` | **2.47** / 42.9 | **3.07** / 48.2 | **4.61** / 43.5 |
| `CubicSpline`, evaluate | **2.62** / 29.5 | **2.56** / 43.5 | **5.11** / 19.8 |
| `CubicSpline`, build | **0.055** / 0.137 | n/a | 0.234 / **0.073** |

## Statistics

16,777,216 elements, except `cov` and `corrcoef` at 8 x 1,048,576. ms, numax /
NumPy or SciPy:

| | Xeon 8559C | EPYC 7R32 | M3 Pro |
|---|---:|---:|---:|
| `norm.cdf` | **2.31** / 505 | **10.0** / 486 | **34.4** / 217 |
| `histogram`, 64 bins | **15.2** / 102 | 159 / **122** | **70.0** / 75.2 |
| `quantile`, 0.5 | **46.0** / 95.5 | 316 / **102** | 151 / **52.8** |
| `cov` | **10.1** / 22.9 | **6.0** / 26.7 | **4.13** / 13.5 |
| `corrcoef` | **9.98** / 23.5 | n/a | **4.01** / 13.6 |

## Derivatives

`grad`, `hvp`, `hessian` and `jacobian` are differentiated at compile time. The
baseline is the same call carried out with the `Gradient` type, which is what
0.4 did. The objective is the Rosenbrock function of `n` variables.

### Derivatives: Intel CPU

One Xeon core, `float64`, nanoseconds, `Gradient` / compile time:

| `n` | `grad` | `hvp` | `hessian` | `jacobian` |
|---:|---:|---:|---:|---:|
| 2 | 14.9 / **1.2** | 64 / **1.6** | 130 / **2.6** | 69 / **10.5** |
| 4 | 271 / **3.3** | 372 / **4.1** | 1,557 / **8.8** | 235 / **19.0** |
| 8 | 634 / **7.9** | 1,888 / **8.6** | 13,933 / **7.5** | 553 / **39.4** |
| 16 | 3,438 / **22.7** | falls back | falls back | 3,007 / **94.1** |
| 24 | 6,487 / **24.3** | falls back | falls back | 3,760 / **175** |

A derivative of more than 512 operations falls back to `Gradient`, to keep
compile times down: a build takes about 1 second longer at 220 operations and 2
seconds longer at 460. `deriv` and `map_deriv` have one input, where `Dual` is
usually faster, so they stay on `Dual`.

### Derivatives: NVIDIA

`grad` inside a B200 kernel over 16,777,216 points, µs:

| `n` | `Gradient` | compile time |
|---:|---:|---:|
| 2 | 154 | **86** |
| 4 | 5,004 | **192** |
| 8 | 22,032 | **2,775** |
| 16 | 95,896 | **7,387** |

## Tuning

### Elements per device thread

`map` takes `width=`. The operators and functions over `Tensor` read a
build-time setting instead:

```bash
mojo build -D NUMAX_GPU_LANES=8 -I . program.mojo
```

B200, µs per call:

| Operation | Elements | 1 (default) | 4 | 8 |
|---|---:|---:|---:|---:|
| `a + b` | 65,536 | 5.5 | 5.4 | 5.5 |
| `a + b` | 1,048,576 | 11.4 | 5.5 | **5.3** |
| `a + b` | 16,777,219 | 85.7 | 38.7 | **31.3** |
| `a + b` | 67,108,864 | 119.5 | 117.1 | **115.8** |
| `exp(a)` | 1,048,576 | 11.2 | 5.6 | **5.5** |
| `exp(a)` | 16,777,219 | 85.5 | 38.5 | **22.2** |
| `exp(a)` | 67,108,864 | 96.1 | 88.0 | **79.1** |

The default stays at 1 because that was fastest or tied on the A10G and the M3
Pro.

### Small matrices

`matmul` over `Array[T, n*n]` stays in registers; over `Tensor` it calls MAX.
Nanoseconds per product on the M3 Pro CPU, where "batched" is one matrix per
SIMD lane:

| `n` | `Tensor` | `Array` | `Array`, batched |
|---:|---:|---:|---:|
| 4 | 102 | 57 | **15** |
| 8 | 143 | 323 | **74** |
| 16 | **366** | 1,870 | 492 |
| 32 | **380** | 14,335 | 3,690 |

## From 0.4 to 0.5

Both versions were built with the same toolchain and run on the same day. MAX's
`matmul`, which did not change, varied by up to 1.6x on the CPU and 1.1x on the
GPU, so smaller differences are noise.

### 0.4 to 0.5: Intel CPU

| Xeon 8559C, ms | Size | 0.4 | 0.5 | Speedup |
|---|---:|---:|---:|---:|
| `cholesky` | 1,024 | 23.1 | 10.6 | 2.2x |
| `cholesky` | 4,096 | 282 | 288 | 1.0x |
| `lu_factor` | 1,024 | 54.4 | 30.5 | 1.8x |
| `solve` | 1,024 | 55.4 | 30.4 | 1.8x |
| `qr_factor` | 1,024 | 96.5 | 39.3 | 2.5x |
| `qr_factor` | 4,096 | 1,821 | 451 | 4.0x |
| `eigh` | 1,024 | 942 | 209 | 4.5x |
| `svd` | 1,024 | 1,752 | 369 | 4.7x |
| `eigvals` | 1,024 | 344 | 218 | 1.6x |
| `fft2` | 512 x 512 | 2.99 | 1.33 | 2.2x |
| SpMV | 99,856 | 0.627 | 0.068 | 9.2x |
| SpMM | 99,856 | 0.819 | 0.218 | 3.7x |
| `cg` | 99,856 | 84.1 | 10.3 | 8.2x |

### 0.4 to 0.5: NVIDIA

| B200, ms | Size | 0.4 | 0.5 | Speedup |
|---|---:|---:|---:|---:|
| `cholesky` | 2,048 | 5.70 | 4.20 | 1.4x |
| `lu_factor` | 2,048 | 33.8 | 15.0 | 2.3x |
| `solve` | 2,048 | 36.9 | 18.2 | 2.0x |
| `qr_factor` | 1,024 | 13.4 | 7.66 | 1.8x |
| `nrm2` | 67,108,864 | 0.120 | 0.076 | 1.6x |
| `dot` | 67,108,864 | 0.141 | 0.110 | 1.3x |
| SpMV | 1,000,000 | 0.0192 | 0.0076 | 2.5x |
| SpMM | 1,000,000 | 0.560 | 0.140 | 4.0x |
| `cg` | 1,000,000 | 38.3 | 5.85 | 6.5x |

Part of the sparse gain is that 0.4 waited for the device inside each product.

`solve` and `qr_factor` are also more accurate, because 0.4 ran their products
in TF32:

| B200, largest error | `n` | 0.4 | 0.5 |
|---|---:|---:|---:|
| `solve`, entry of `Ax - b`, `b` in [-8, 8] | 1,024 | 9.0 | 0.0088 |
| `solve`, entry of `Ax - b`, `b` in [-8, 8] | 2,048 | 74 | 0.091 |
| `qr_factor`, entry of `QᵀQ - I` | 1,024 | 1.0e-3 | 2.0e-5 |

## Accuracy

`pixi run accuracy` checks 88 function and domain pairs at `float64` against
50-digit `mpmath` references. `exp`, `ln` and `erf` are within 1 ulp, and most
special functions are within 1e-13 relative. `yv`, `airy`, `lambertw` and one
`betaincinv` case are between 1e-13 and 2e-12. The short polynomial forms are
looser: `j0`, `j1`, `y0` and `y1` are good to about 4e-8 absolute, and
`default_erf_approx` to 1.4e-7. The
[accuracy tables](../bench/accuracy/README.md) have every row.

## Reproduce

| Problem | numax | Baseline (`pixi run -e bench-python`) |
|---|---|---|
| Elementwise | `bench`, `bench-elementwise`, `bench-gpu`, `bench-roofline`, `bench-fusion` | `bench-torch`, `bench-cupy`, `bench-numpy`, `bench-mlx` |
| BLAS-1 | `bench-blas1-gpu` | `bench-torch-linalg`, `bench-cupy-linalg` |
| Dense linear algebra | `bench-linalg`, `bench-linalg-gpu`, `bench-matmul`, `bench-einsum-gpu` | `bench-scipy-linalg`, `bench-torch-linalg`, `bench-cupy-linalg` |
| Sparse | `bench-sparse-gpu` | none |
| FFT | `bench-fft` | `bench-scipy-fft` |
| Signal | `bench-signal` | `bench-scipy-signal` |
| Interpolation | `bench-interpolate` | `bench-scipy-interpolate` |
| Statistics | `bench-stats` | `bench-scipy-stats` |

Run a numax task with `pixi run bench-fft`, for example. The sparse baselines and
the derivative tables came from one-off scripts that are not in the repository.
[`bench/README.md`](../bench/README.md) describes the method behind each one.
