"""`numax.integrate`: quadrature and initial-value problem solvers.

```mojo
from numax.integrate import trapezoid, simpson, cumulative_trapezoid, quad, solve_ivp
```

Two tiers under one import. A name the two tiers share is one function
with two overloads, picked by the argument -- a `Tensor` takes the device
tier, an `Array[T, n]` of `FloatLike` values the register tier -- and the
register tier's own names are exported here too:

| Tier | Holds | Good for |
| --- | --- | --- |
| `Tensor`, `SIMD`-only, tier 2 | samples the caller already holds: `trapezoid(y, dx)`, `simpson(y, x)`, `cumulative_trapezoid`, `cumulative_simpson`, `romb` -- `scipy.integrate`'s own signatures; and a system whose state is a `Tensor`: `rk4_system`, `dopri5`, `solve_ivp` (with `t_eval`, `dense_output` and an `event` returning an `IVPSolution`), every stage an `elementwise` launch on the state's device |
| `Array[T, n]` and `FloatLike`, tier 1 | a `FloatLike` integrand: `gauss_legendre[f](a, b)`, `simpson[f](a, b)`, `trapezoid[f](a, b)`, and the fixed-step `rk4`/`dopri5` |

`solve_bvp` (`bvp`) is SciPy's collocation solver for two-point
boundary-value problems over `Tensor` states, every phase a device
kernel at `gpu=True`.

It also carries the adaptive scalar
drivers -- `quad`, `quad_vec`, the scalar `solve_ivp`, `solve_ivp_stiff` --
plus the fixed-order `fixed_quad` and the product-rule `dblquad` --
which take a `FloatLike` integrand but iterate to a tolerance on the host,
so they are tier 2 and belong to neither tier's type; they stay where they
were. `solve_ivp` is therefore two overloads under one name: a `Float64`
state and a `Tensor` one, with the same controller, and a test pins them
step for step at `n == 1`.

Because the integrand of the `Array` tier is a `FloatLike` kernel,
differentiating through an integral is just calling the same quadrature at
`Dual`. The sample-taking rules here have no such property -- they never
see the function -- and are the ones a caller reaches for with data rather
than a formula.
"""

from .integrate import (
    DenseOutput,
    IVPSolution,
    ScalarIVPResult,
    QuadResult,
    IVPResult,
    quad,
    dblquad,
    tplquad,
    fixed_quad,
    quad_vec,
    solve_ivp,
    solve_ivp_stiff,
)
from .stiff import StiffIVPResult, solve_ivp_bdf, solve_ivp_radau
from .bvp import BVPResult, solve_bvp
from .ode import Step, dopri5, dopri5_step, rk4_system
from .quadrature import (
    cumulative_simpson,
    cumulative_trapezoid,
    romb,
    simpson,
    trapezoid,
)
from ._array import (
    dopri5_with_error,
    gauss_legendre,
    rk4,
)
