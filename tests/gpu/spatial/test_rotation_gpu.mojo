"""GPU test for `Rotation.apply` on device-resident vectors."""

from max.gpu.host import DeviceContext
from std.math import pi
from std.testing import TestSuite, assert_almost_equal

from numax.core.tensor import Static
from numax.spatial import Rotation

comptime f32 = DType.float32


def test_rotation_apply_gpu() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    var r = Rotation.from_euler("zyx", [0.4, -0.3, 0.7])
    var h_in = Static[f32, 4, 3](
        [
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.5,
            -2.0,
            0.5,
        ],
        cpu,
    )
    var d_in = Static[f32, 4, 3](
        [
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.5,
            -2.0,
            0.5,
        ],
        gpu,
    )
    var h_out = r.apply[gpu=False](h_in).to_host()
    var d_out = r.apply[gpu=True](d_in).to_host()
    for i in range(12):
        assert_almost_equal(d_out[i], h_out[i], atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
