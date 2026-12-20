---
title: 2-D wave packets and two-source interference
section: Examples
order: 3
summary: Building 2-D coordinate grids with meshgrid, evaluating fields in one binary map, measuring interference fringes, and computing exact geometric sensitivities via Dual.
---

# 2-D wave packets and two-source interference

These two physics examples combine coordinate grids (`linspace` + `meshgrid`), vectorized 2-D field evaluation (`map`), host reductions (`sum`), and exact parameter sensitivities (`Dual`) in compact, readable Mojo programs.

---

## 2-D Gaussian wave packet and spread sensitivity

**Source:** [`examples/intermediate/wave_packet.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/wave_packet.mojo)
**Run:** `pixi run example-wave-packet`

Consider a 2-D Gaussian wave packet with envelope width $\sigma = 1.5$ and carrier wavenumber $k_x = 3.0$:

$$\psi(x, y) = \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right) e^{i k_x x}$$

Its probability density $|\psi(x, y)|^2 = \exp(-(x^2 + y^2)/\sigma^2)$ hides the carrier completely because $|e^{i k_x x}| = 1$, while the sign changes of $\operatorname{Re}\psi$ along $y = 0$ recover the carrier fringes. The analytic second moment along $x$ is $\langle x^2 \rangle = \sigma^2 / 2$, so its sensitivity to width is $\partial \langle x^2 \rangle / \partial \sigma = \sigma$. Writing the 4,096-point midpoint quadrature `second_moment` against `FloatLike` lets `Dual` compute that sensitivity from the same function body.

```mojo
from std.math import cos, exp, sin
from max.gpu.host import DeviceContext

from numax import Dual, FloatLike, Plain
from numax.core.tensor import Static, linspace, meshgrid
from numax.core.ops import add, multiply
from numax.stats import sum
from numax.core.functional import map

comptime dtype = DType.float64
comptime P = Plain[dtype]
comptime n = 48
comptime extent = 6.0
comptime sigma = 1.5
comptime k_x = 3.0
comptime moment_points = 4096
comptime moment_extent = 12.0


def packet_re[
    dtype: DType, w: Int
](x: SIMD[dtype, w], y: SIMD[dtype, w]) -> SIMD[dtype, w] where dtype.is_floating_point():
    var envelope = exp(-(x * x + y * y) / SIMD[dtype, w](2 * sigma * sigma))
    return envelope * cos(SIMD[dtype, w](k_x) * x)


def packet_im[
    dtype: DType, w: Int
](x: SIMD[dtype, w], y: SIMD[dtype, w]) -> SIMD[dtype, w] where dtype.is_floating_point():
    var envelope = exp(-(x * x + y * y) / SIMD[dtype, w](2 * sigma * sigma))
    return envelope * sin(SIMD[dtype, w](k_x) * x)


def second_moment[T: FloatLike](width: T) -> T:
    """Midpoint quadrature for <x^2> with fixed iteration count (Tier 1)."""
    var step = T.constant(2.0 * moment_extent / Float64(moment_points))
    var weighted = T.constant(0.0)
    var total = T.constant(0.0)
    var inv_width_sq = T.one() / (width * width)
    for i in range(moment_points):
        var x = T.constant(-moment_extent) + step * T.constant(Float64(i) + 0.5)
        var density = (-(x * x * inv_width_sq)).exp()
        weighted = weighted + x * x * density
        total = total + density
    return weighted / total


def main() raises:
    var ctx = DeviceContext.cpu()
    var axis_x = linspace[n](-extent, extent, ctx=ctx)
    var axis_y = linspace[n](-extent, extent, ctx=ctx)
    var grid = meshgrid(axis_x, axis_y)

    var re = Static[dtype, n, n](ctx)
    var im = Static[dtype, n, n](ctx)
    map[step=packet_re[dtype, _], width=4](grid[0], grid[1], re)
    map[step=packet_im[dtype, _], width=4](grid[0], grid[1], im)

    var density = add(multiply(re, re), multiply(im, im))
    var cell = (2.0 * extent / Float64(n - 1)) ** 2
    print("sum |psi|^2 dA =", Float64(sum(density)) * cell)

    # Count sign changes of Re(psi) along y = 0 to recover the carrier fringes
    var re_values = re.to_host()
    var mid = n // 2
    var crossings = 0
    for c in range(1, n):
        if (Float64(re_values[mid * n + c - 1]) < 0.0) != (
            Float64(re_values[mid * n + c]) < 0.0
        ):
            crossings += 1
    print("Re(psi) sign crossings along y = 0:", crossings)

    # Spread and exact sensitivity from one FloatLike quadrature body
    var at_plain = second_moment(P(sigma))
    var at_dual = second_moment(Dual[P](P(sigma), P(1.0)))
    print("<x^2>           =", at_plain, " (analytic:", sigma * sigma / 2.0, ")")
    print("d<x^2>/d(sigma) =", at_dual.deriv, " (analytic:", sigma, ")")
```

Note: for a complex-valued 2-D field that you also want to Fourier-transform in momentum space, wrap the two real tensors into `StaticComplex[dtype, n, n](re^, im^)` and pass it to `numax.fft.fft2`.

---

## Two-source interference and phase sensitivity

**Source:** [`examples/intermediate/interference.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/interference.mojo)
**Run:** `pixi run example-interference`

Two coherent point sources separated by $d = 1.1$ along $y$ emit 2-D cylindrical waves at wavenumber $k = 12.0$:

$$I(x, y) = \left(\frac{\cos(k r_1)}{\sqrt{r_1}} + \frac{\cos(k r_2)}{\sqrt{r_2}}\right)^2, \qquad r_{1,2} = \sqrt{x^2 + (y \mp d/2)^2}$$

One binary `map` evaluates the entire $40 \times 76$ field over the `meshgrid`. Walking the far-field column $x = 10$ detects every bright fringe and measures the mean fringe spacing. Evaluating `fringe_phase[T: FloatLike]` at `Dual` returns the exact sensitivity $\partial \Delta\phi / \partial d$ of the far-field path difference $\Delta\phi = k(r_1 - r_2)$ to slit separation.

```mojo
from std.math import cos, sqrt
from max.gpu.host import DeviceContext

from numax import Dual, FloatLike, Plain
from numax.core.tensor import Static, linspace, meshgrid
from numax.core.functional import map

comptime dtype = DType.float64
comptime P = Plain[dtype]
comptime rows = 40
comptime cols = 76
comptime k = 12.0
comptime separation = 1.1


def two_source_field[
    dtype: DType, w: Int
](x: SIMD[dtype, w], y: SIMD[dtype, w]) -> SIMD[dtype, w] where dtype.is_floating_point():
    var half = SIMD[dtype, w](separation * 0.5)
    var r1 = sqrt(x * x + (y - half) * (y - half)) + SIMD[dtype, w](1e-6)
    var r2 = sqrt(x * x + (y + half) * (y + half)) + SIMD[dtype, w](1e-6)
    var total = cos(SIMD[dtype, w](k) * r1) / sqrt(r1) + cos(SIMD[dtype, w](k) * r2) / sqrt(r2)
    return total * total


def fringe_phase[T: FloatLike](gap: T) -> T:
    """Path-difference phase k*(r1 - r2) at fixed far-field point (9.0, 1.5)."""
    var x = T.constant(9.0)
    var y = T.constant(1.5)
    var half = gap / T.constant(2.0)
    var dy1 = y - half
    var dy2 = y + half
    var r1 = (x * x + dy1 * dy1).sqrt()
    var r2 = (x * x + dy2 * dy2).sqrt()
    return T.constant(k) * (r1 - r2)


def main() raises:
    var ctx = DeviceContext.cpu()
    var axis_x = linspace[cols](0.15, 10.0, ctx=ctx)
    var axis_y = linspace[rows](-4.0, 4.0, ctx=ctx)
    var grid = meshgrid(axis_x, axis_y)

    var field = Static[dtype, rows, cols](ctx)
    map[step=two_source_field[dtype, _], width=4](grid[0], grid[1], field)

    # Detect local maxima down the far column x = 10
    var values = field.to_host()
    var axis = axis_y.to_host()
    var far = cols - 1
    var maxima = List[Float64]()
    for r in range(1, rows - 1):
        var here = Float64(values[r * cols + far])
        if here > Float64(values[(r - 1) * cols + far]) and here >= Float64(
            values[(r + 1) * cols + far]
        ):
            maxima.append(Float64(axis[r]))

    print("Bright fringes at x = 10:", len(maxima), "maxima")
    if len(maxima) > 1:
        var spacing = 0.0
        for i in range(1, len(maxima)):
            spacing += maxima[i] - maxima[i - 1]
        print("Mean fringe spacing:", spacing / Float64(len(maxima) - 1))

    # Exact sensitivity of far-field phase to slit separation
    var at_plain = fringe_phase(P(separation))
    var at_dual = fringe_phase(Dual[P](P(separation), P(1.0)))
    print("Phase difference       =", at_plain, "rad")
    print("d(phase)/d(separation) =", at_dual.deriv, "rad per unit")
    print("1% slit shift moves phase by", at_dual.deriv.v * separation * 0.01, "rad")
```
