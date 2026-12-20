---
title: Quantum harmonic oscillator on CPU and GPU
section: Examples
order: 1
summary: One FloatLike Hamiltonian function producing ground-state energy, Hellmann-Feynman sensitivity, Newton frequency inversion, and a 256-well GPU sweep.
---

# Quantum harmonic oscillator on CPU and GPU

**Source:** [`examples/advanced/quantum_well.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/quantum_well.mojo)
**Run:** `pixi run example-quantum-well` (requires a Metal or CUDA GPU for the second half; the first half runs on any CPU).

This example ties together both axes of νMAX in a single physical problem: one `FloatLike` function written once answers four distinct questions on both CPU SIMD lanes and GPU threads, without writing a derivative rule, a second solver, or a separate device kernel.

## The physical problem

The 1-D stationary Schrödinger equation for a harmonic oscillator of frequency $\omega$ (in natural units $\hbar = m = 1$) is:

$$-\frac{1}{2}\psi''(x) + \frac{1}{2}\omega^2 x^2 \psi(x) = E \psi(x)$$

In the continuum, the ground-state energy is $E_0(\omega) = \tfrac{1}{2}\omega$, its sensitivity to trap frequency is $dE_0/d\omega = \tfrac{1}{2}$ (by the Hellmann-Feynman theorem), and the frequency that places the ground state at $E_0 = 1$ is $\omega = 2$.

Discretizing $x \in [-4, 4]$ on $n = 24$ uniform grid points with spacing $\Delta x = 8 / (n - 1)$ and second-order finite differences produces a symmetric tridiagonal $24 \times 24$ Hamiltonian matrix $H(\omega)$:

$$H_{ii} = \frac{1}{\Delta x^2} + \frac{1}{2}\omega^2 x_i^2, \qquad H_{i,i\pm 1} = -\frac{1}{2\Delta x^2}$$

## One function, four answers

`ground_energy[T: FloatLike]` assembles $H$ in a register-resident `Array[T, n * n]`, calls the Tier 1 symmetric eigensolver `eigh[T, n](H)`, and extracts the smallest eigenvalue using the branchless `min_of` helper. Because `eigh` is Tier 1 (fixed Jacobi sweep count, no data-dependent sorting), the eigenvalues return unsorted; folding with `min_of` keeps the entire body branchless so `Dual` differentiates cleanly through whichever eigenvalue wins.

```mojo
from max.gpu.host import DeviceContext

from numax.core.numeric import min_of
from numax.core.functional import map
from numax.linalg import eigh
from numax.optimize import newton
from numax.prelude import *

comptime dtype = f32
comptime P = Plain[dtype]
comptime n = 24  # grid points over [-4, 4]
comptime dx = 8.0 / (n - 1)
comptime kinetic = 1.0 / (dx * dx)
comptime sweep = 256
comptime Sweep = Static[dtype, sweep]


def ground_energy[T: FloatLike](w: T) -> T:
    """Lowest eigenvalue of the discretized Hamiltonian. Tier 1."""
    var H = zeros[T, n * n]()
    var x = T.constant(-4.0)
    for i in range(n):
        H[i * n + i] = T.constant(kinetic) + w * w * x * x / T.constant(2.0)
        if i + 1 < n:
            H[i * n + i + 1] = T.constant(-0.5 * kinetic)
            H[(i + 1) * n + i] = T.constant(-0.5 * kinetic)
        x = x + T.constant(dx)

    var energies = eigh[T, n](H)[0].copy()
    var lowest = energies[0].copy()
    for i in range(1, n):
        lowest = min_of(lowest, energies[i])
    return lowest^


def detuning[T: FloatLike](w: T) -> T:
    """Zero exactly where the ground state sits at E = 1. Tier 1."""
    return ground_energy(w) - T.one()
```

### Launching 256 wells per pass on CPU SIMD and GPU

Three thin `map` step functions wrap `ground_energy` at three different conformers:

1. `energy_step`: evaluates `ground_energy` at `Plain[f32, w]`, running one full $24 \times 24$ eigensolve per SIMD lane on CPU or per thread on GPU.
2. `sensitivity_step`: evaluates the exact same function at `Dual[Plain[f32, w]]`, differentiating through every Jacobi rotation in `eigh` to produce $dE_0/d\omega$ directly.
3. `inversion_step`: calls fixed-iteration `newton[f=detuning]` inside each thread, where every Newton iteration runs a `Dual` eigensolve to invert $E_0(\omega) = 1$ from 256 different initial guesses $\omega_0 \in [0.5, 4.0]$.

```mojo
def energy_step[w: Int](ws: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """E0(w) for a lane-vector of frequencies: one eigensolve per lane."""
    return ground_energy(Plain[dtype, w](ws)).v


def sensitivity_step[w: Int](ws: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """dE0/dw for the same frequencies at Dual, seeded to 1."""
    comptime Pw = Plain[dtype, w]
    return ground_energy(Dual[Pw](Pw(ws), Pw.constant(1.0))).deriv.v


def inversion_step[w: Int](guesses: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """Frequency putting E0 at 1 by Newton from each lane's starting guess."""
    return newton[f=detuning](Plain[dtype, w](guesses)).v


def widest_gap(a: Sweep, b: Sweep) raises -> Float64:
    var xs = a.to_host()
    var ys = b.to_host()
    var widest = 0.0
    for i in range(sweep):
        var gap = Float64(abs(xs[i] - ys[i]))
        if gap > widest:
            widest = gap
    return widest


def main() raises:
    print("one well, one function")
    print("  E0(w=1)   =", ground_energy(P.constant(1.0)), " continuum 0.5")
    var slope = ground_energy(Dual[P].seed(1.0)).deriv.copy()
    print("  dE0/dw    =", slope, " continuum 0.5")
    print("  E0 = 1 at =", newton[f=detuning](P.constant(1.0)), " continuum 2.0")

    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()
    print("\n256 wells at once, on", gpu.api(), "and on the CPU")

    var device_ws = linspace[sweep, dtype](0.5, 2.0, ctx=gpu)
    var host_ws = linspace[sweep, dtype](0.5, 2.0, ctx=cpu)
    var device_guesses = linspace[sweep, dtype](0.5, 4.0, ctx=gpu)
    var host_guesses = linspace[sweep, dtype](0.5, 4.0, ctx=cpu)

    var device_es = zeros[dtype, sweep](gpu)
    var device_slopes = zeros[dtype, sweep](gpu)
    var device_roots = zeros[dtype, sweep](gpu)
    var host_es = zeros[dtype, sweep](cpu)
    var host_slopes = zeros[dtype, sweep](cpu)
    var host_roots = zeros[dtype, sweep](cpu)

    comptime Layout = Sweep.LayoutType
    gpu.enqueue_function[map[LayoutType=Layout, step=energy_step, gpu=True]](
        device_ws, device_es, grid_dim=4, block_dim=64
    )
    gpu.enqueue_function[map[LayoutType=Layout, step=sensitivity_step, gpu=True]](
        device_ws, device_slopes, grid_dim=4, block_dim=64
    )
    gpu.enqueue_function[map[LayoutType=Layout, step=inversion_step, gpu=True]](
        device_guesses, device_roots, grid_dim=4, block_dim=64
    )
    gpu.synchronize()

    map[step=energy_step](host_ws, host_es)
    map[step=sensitivity_step](host_ws, host_slopes)
    map[step=inversion_step](host_guesses, host_roots)

    var gpu_es = device_es.to_host()
    var gpu_slopes = device_slopes.to_host()
    var gpu_roots = device_roots.to_host()
    print("  E0(w=2)          GPU", gpu_es[sweep - 1], " continuum 1.0")
    print("  dE0/dw at w=2    GPU", gpu_slopes[sweep - 1], " continuum 0.5")
    print(
        "  E0 = 1 at        GPU",
        gpu_roots[0],
        "from w0 = 0.5,",
        gpu_roots[sweep - 1],
        "from w0 = 4.0",
    )
    print("  widest GPU/CPU gap, E0    :", widest_gap(device_es, host_es))
    print("  widest GPU/CPU gap, dE0/dw:", widest_gap(device_slopes, host_slopes))
    print("  widest GPU/CPU gap, root  :", widest_gap(device_roots, host_roots))
```

## What to watch out for

- **Discretization error vs library error.** On 24 points over $[-4, 4]$, $E_0(\omega=1) \approx 0.4962$ against the continuum $0.5$. The `Dual` derivative ($0.4923$) is exact for the *discretized* matrix operator, inheriting the same grid offset.
- **Register footprint caps $n$.** Holding a $24 \times 24$ matrix in `Array[T, n*n]` takes 2.3 KB per GPU thread at `Plain[f32]` and 4.6 KB at `Dual[Plain[f32]]`. Moving to $n = 32$ roughly quadruples compile time for a 0.2% grid gain. For larger Hamiltonians, switch to the `Tensor`-tier `eigh` or `numax.sparse.eigsh`.
- **Metal requires `f32`.** Because Apple Metal has no `float64`, the whole example stays in `f32`. On Metal, GPU and CPU results match bit-for-bit; on CUDA they agree within $\sim 1.4 \times 10^{-5}$ due to hardware `float32` math instructions.
