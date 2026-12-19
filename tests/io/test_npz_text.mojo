"""Tests for `.npz` archives (`savez`/`loadz`/`NpzArchive`) and delimited
text I/O (`savetxt`/`loadtxt`/`loadtxt_1d`)."""

from max.gpu.host import DeviceContext
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from numax.core.tensor import Static
from numax.io import NpzArchive, loadtxt, loadtxt_1d, loadz, savetxt, savez


def test_npz_roundtrip_multiple_tensors() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[DType.float64, 2, 3]([1.5, -2.25, 3.0, 4.125, 0.0, 6.5], ctx)
    var b = Static[DType.int32, 4]([10, -20, 30, 40], ctx)
    var c = Static[DType.float32, 2]([0.5, -1.5], ctx)

    var path = "/tmp/numax_test_archive.npz"
    savez(path, "weights", a, "indices", b, "bias", c)

    var npz = loadz(path)
    var keys = npz.files()
    assert_equal(len(keys), 3)
    assert_true(npz.contains("weights"))
    assert_true(npz.contains("indices"))
    assert_true(npz.contains("bias"))
    assert_true(not npz.contains("missing"))

    var a_out = npz.get[DType.float64, 2, 3]("weights")
    for i in range(6):
        assert_almost_equal(a_out[i], a[i], atol=1e-15)

    var b_out = npz.get_dyn[DType.int32, 1]("indices")
    assert_equal(b_out.dim_at(0), 4)
    for i in range(4):
        assert_equal(b_out[i], b[i])

    var c_out = npz.get[DType.float32, 2]("bias")
    assert_almost_equal(c_out[0], Float32(0.5), atol=1e-6)
    assert_almost_equal(c_out[1], Float32(-1.5), atol=1e-6)

    with assert_raises(contains="not found"):
        _ = npz.get[DType.float64, 2]("missing")


def test_savetxt_and_loadtxt_whitespace_and_csv() raises:
    var ctx = DeviceContext.cpu()
    var mat = Static[DType.float64, 2, 3](
        [1.25, -2.5, 3.75, 0.0, 1.5e-3, -4.2e2], ctx
    )
    var txt_path = "/tmp/numax_test_matrix.txt"
    savetxt(txt_path, mat, delimiter=" ", header="x y z")

    var loaded = loadtxt[DType.float64](txt_path)
    assert_equal(loaded.dim_at(0), 2)
    assert_equal(loaded.dim_at(1), 3)
    for i in range(6):
        assert_almost_equal(loaded[i], mat[i], atol=1e-12)

    var csv_path = "/tmp/numax_test_matrix.csv"
    savetxt(csv_path, mat, delimiter=",", header="col0,col1,col2")
    var csv_loaded = loadtxt[DType.float64](csv_path, delimiter=",")
    assert_equal(csv_loaded.dim_at(0), 2)
    assert_equal(csv_loaded.dim_at(1), 3)
    for i in range(6):
        assert_almost_equal(csv_loaded[i], mat[i], atol=1e-12)

    var skip_loaded = loadtxt[DType.float64](
        csv_path, delimiter=",", skiprows=2
    )
    assert_equal(skip_loaded.dim_at(0), 1)
    assert_almost_equal(skip_loaded[0, 1], 1.5e-3, atol=1e-12)

    var vec = Static[DType.float64, 4]([10.0, 20.5, -3.25, 42.0], ctx)
    var vec_path = "/tmp/numax_test_vec.txt"
    savetxt(vec_path, vec)
    var vec_out = loadtxt_1d[DType.float64](vec_path)
    assert_equal(vec_out.size(), 4)
    for i in range(4):
        assert_almost_equal(vec_out[i], vec[i], atol=1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
