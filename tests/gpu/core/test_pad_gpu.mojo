"""`pad` at `gpu=True`, against the host, for all three modes (`pad_constant`,
`pad_reflect`, `pad_edge`) at rank 1 and rank 2 via MAX 26.8's `nn.pad_gpu`."""

from std.testing import TestSuite, assert_almost_equal, assert_false

from max.gpu.host import DeviceContext

from numax.core.tensor import Static, pad, pad_constant, pad_edge, pad_reflect

comptime f32 = DType.float32


def test_pad_1d_all_modes_on_the_device_match_the_host() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()
    var values: List[Scalar[f32]] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var gd = Static[f32, 5](values.copy(), gpu)
    var hc = Static[f32, 5](values^, cpu)

    var dc = pad[before=2, after=3, mode=pad_constant, gpu=True](
        gd, Scalar[f32](-1.0)
    )
    var cc = pad[before=2, after=3, mode=pad_constant](hc, Scalar[f32](-1.0))
    assert_false(dc.on_host())
    var dch = dc.to_host()
    var cch = cc.to_host()
    for i in range(10):
        assert_almost_equal(dch[i], cch[i], atol=1e-6)

    var dr = pad[before=2, after=3, mode=pad_reflect, gpu=True](gd)
    var cr = pad[before=2, after=3, mode=pad_reflect](hc)
    assert_false(dr.on_host())
    var drh = dr.to_host()
    var crh = cr.to_host()
    for i in range(10):
        assert_almost_equal(drh[i], crh[i], atol=1e-6)

    var de = pad[before=2, after=3, mode=pad_edge, gpu=True](gd)
    var ce = pad[before=2, after=3, mode=pad_edge](hc)
    assert_false(de.on_host())
    var deh = de.to_host()
    var ceh = ce.to_host()
    for i in range(10):
        assert_almost_equal(deh[i], ceh[i], atol=1e-6)


def test_pad_2d_all_modes_on_the_device_match_the_host() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()
    var values: List[Scalar[f32]] = [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
    ]
    var gd = Static[f32, 3, 3](values.copy(), gpu)
    var hc = Static[f32, 3, 3](values^, cpu)

    var dc = pad[top=1, bottom=2, left=2, right=1, mode=pad_constant, gpu=True](
        gd, Scalar[f32](9.5)
    )
    var cc = pad[top=1, bottom=2, left=2, right=1, mode=pad_constant](
        hc, Scalar[f32](9.5)
    )
    assert_false(dc.on_host())
    var dch = dc.to_host()
    var cch = cc.to_host()
    for i in range(36):
        assert_almost_equal(dch[i], cch[i], atol=1e-6)

    var dr = pad[top=1, bottom=2, left=2, right=1, mode=pad_reflect, gpu=True](
        gd
    )
    var cr = pad[top=1, bottom=2, left=2, right=1, mode=pad_reflect](hc)
    assert_false(dr.on_host())
    var drh = dr.to_host()
    var crh = cr.to_host()
    for i in range(36):
        assert_almost_equal(drh[i], crh[i], atol=1e-6)

    var de = pad[top=1, bottom=2, left=2, right=1, mode=pad_edge, gpu=True](gd)
    var ce = pad[top=1, bottom=2, left=2, right=1, mode=pad_edge](hc)
    assert_false(de.on_host())
    var deh = de.to_host()
    var ceh = ce.to_host()
    for i in range(36):
        assert_almost_equal(deh[i], ceh[i], atol=1e-6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
