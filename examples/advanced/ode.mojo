"""Integrating an ODE ensemble, one GPU thread per trajectory.

A fixed-step integrator has no data-dependent control flow: every
trajectory takes the same number of steps with the same number of stages,
regardless of what the solution does. That makes the whole integration
usable as a kernel for `map_kernel`, so an ensemble of initial conditions
parallelizes the obvious way -- one thread, one trajectory, integrated to
completion independently.

The same `trajectory` function runs on both paths here. Storage is a `Tensor` on
either device, and the tensors are what the walk takes: the CPU version walks
them at native SIMD width, so each vector lane is a separate
trajectory; the GPU version launches one thread per element. Neither needed
anything written twice, and the two agree to within float32 rounding.

The example also shows the sensitivity that comes free with the integrator:
seeding the initial condition as a `Dual` returns `dy(t1)/dy0` alongside
`y(t1)`, computed by the same integration rather than by a second pass or a
finite difference.

Run with: `pixi run example-ode` (needs a GPU; the CPU half runs anywhere).
"""

from max.gpu.host import DeviceContext
from std.math import exp as exp_f64

from numax import FloatLike, Static, map_deriv, map_kernel
from numax.integrate import rk4

comptime dtype = DType.float32
comptime n = 1024
comptime num_steps = 64
comptime t_final = 1.0


def cooling[U: FloatLike](t: U, y: U) -> U:
    """Newton cooling toward an ambient value that itself drifts:
    `dy/dt = -1.5*(y - sin(t))`.

    Nonlinear enough in `t` that no closed form is worth writing, which is
    the point -- the ensemble is what's being demonstrated, not the answer.
    """
    return -(U.constant(1.5) * (y - t.sin()))


def trajectory[U: FloatLike](y0: U) -> U:
    """One trajectory, integrated to completion. Its derivative in `y0` is
    the same integrator at `Dual`, which `map_deriv` supplies."""
    return rk4[f=cooling, num_steps=num_steps](
        U.constant(0.0), y0, U.constant(t_final)
    )


def main() raises:
    var ctx = DeviceContext()
    print("GPU API:", ctx.api())
    print("ensemble:", n, "trajectories,", num_steps, "RK4 steps each")
    print()

    comptime Ensemble = Static[dtype, n]

    # Initial conditions spread across [-2, 2].
    var host_y0 = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        host_y0.append(Scalar[dtype](i) * (4.0 / Scalar[dtype](n)) - 2.0)

    var y0 = Ensemble(host_y0.copy(), ctx)
    # One launch, both answers: `y(t_final)` and `dy(t_final)/dy0`.
    var fused = map_deriv[trajectory, gpu=True](y0)

    # The same kernel on CPU, at native SIMD width.
    var cpu = DeviceContext.cpu()
    var cpu_in = Ensemble(host_y0.copy(), cpu)
    var cpu_out = map_kernel[trajectory](cpu_in)

    var gpu_yt = fused[0].to_host()
    var gpu_s = fused[1].to_host()
    var host_yt = cpu_out.to_host()

    var worst = Float64(0.0)
    for i in range(n):
        var diff = abs(Float64(gpu_yt[i]) - Float64(host_yt[i]))
        if diff > worst:
            worst = diff
    print("     y0        y(1) gpu     y(1) cpu    dy(1)/dy0")
    for i in range(0, n, n // 8):
        print(
            "  ",
            host_y0[i],
            "  ",
            gpu_yt[i],
            "  ",
            host_yt[i],
            "  ",
            gpu_s[i],
        )
    print()
    print("worst gpu-vs-cpu difference:", worst)

    # The equation is linear in y, so dy(t)/dy0 = exp(-1.5*t) for every
    # trajectory regardless of where it started -- a closed form the
    # integrator was never told about.
    print(
        "dy(1)/dy0 should be exp(-1.5) =",
        exp_f64(-1.5),
        "for every trajectory",
    )
