---
title: Image processing and data I/O
section: Use-Case Guides
order: 8
summary: N-dimensional image filters, CPU/GPU B-spline transforms, morphology, labeling, Euclidean distance transforms, and byte-compatible .npy/.npz/text I/O with full examples.
---

# Image processing and data I/O

`numax.ndimage` provides N-dimensional filtering, geometric interpolation, connected-component measurements, and morphology for rank 1 through 8 tensors. `numax.io` exchanges tensors cleanly with NumPy (`.npy`, `.npz`), delimited text files, and νMAX's native `NMX1` binary format.

## N-dimensional image processing (`numax.ndimage`)

Always import `numax.ndimage` by subpackage (`from numax.ndimage import gaussian_filter, zoom, label`). It is kept out of `numax.prelude` and the flat `numax` root because its N-D `convolve` and `correlate` have different semantics from `numax.signal`'s 1-D convolution.

| Task | Functions | Notes |
|---|---|---|
| Linear and rank filters | `gaussian_filter`, `uniform_filter`, `median_filter`, `minimum_filter`, `maximum_filter`, `convolve`, `correlate` | Supports rank 1 to 8, per-axis `sigma`/`size`, and SciPy boundary modes (`reflect`, `constant`, `nearest`, `mirror`, `wrap`) |
| Geometric B-spline transforms | `zoom`, `shift`, `rotate`, `affine_transform`, `map_coordinates` | Prefiltered B-spline interpolation on CPU and GPU |
| Connected components and measurements | `label`, `find_objects`, `sum_labels`, `center_of_mass` | Matches SciPy's component numbering and structuring elements |
| Binary and greyscale morphology | `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes`, `grey_erosion`, `grey_dilation` | Structuring-element operations on masks and intensity images |
| Distance transforms | `distance_transform_edt` | Exact Euclidean distance transform |

## End-to-end image segmentation and measurement

**Source:** [`examples/intermediate/image_processing.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/image_processing.mojo)
**Run:** `pixi run example-image-processing`

This complete example constructs a $48 \times 48$ synthetic image containing two disks (radius 8 at $(14, 14)$ and radius 6 at $(32, 34)$) on top of sinusoidal background stripes, washes out the stripes with `gaussian_filter`, thresholds to a binary mask, counts and numbers the disks in raster order with `label`, measures each disk's exact radius from its center pixel with `distance_transform_edt`, peels one ring with `binary_erosion`, and upsamples the image $2\times$ with cubic B-spline `zoom`:

```mojo
from std.math import sin, sqrt
from numax.core.tensor import Static
from numax.ndimage import (
    binary_erosion, distance_transform_edt, gaussian_filter, label, zoom,
)

comptime dtype = DType.float64
comptime side = 48


def image() raises -> Static[dtype, side, side]:
    """Two disks (radius 8 at (14,14) and radius 6 at (32,34)) on background stripes."""
    var values = List[Scalar[dtype]](capacity=side * side)
    for r in range(side):
        for c in range(side):
            var v = 0.3 * sin(2.0943951 * Float64(c))
            var d1 = sqrt(Float64((r - 14) ** 2 + (c - 14) ** 2))
            var d2 = sqrt(Float64((r - 32) ** 2 + (c - 34) ** 2))
            if d1 <= 8.0 or d2 <= 6.0:
                v += 1.0
            values.append(Scalar[dtype](v))
    return Static[dtype, side, side](values^)


def count_fg(mask: List[Scalar[dtype]]) -> Int:
    var total = 0
    for i in range(len(mask)):
        if mask[i] != 0:
            total += 1
    return total


def main() raises:
    var img = image()

    # 1. Smooth background stripes away with a Gaussian filter, then threshold
    var smooth = gaussian_filter(img, 1.5).to_host()
    var mask_values = List[Scalar[dtype]](capacity=side * side)
    for i in range(side * side):
        mask_values.append(Scalar[dtype](1.0) if smooth[i] > 0.5 else 0.0)
    var mask = Static[dtype, side, side](mask_values.copy())
    print("foreground pixels after smoothing:", count_fg(mask_values))

    # 2. Connected-component labeling in SciPy raster order
    var labeled = label(mask)
    var lab = labeled.labels.to_host()
    print("components:", labeled.num_features, "labels:", lab[14 * side + 14], lab[32 * side + 34])

    # 3. Exact Euclidean distance transform recovers each disk's radius at its center
    var edt = distance_transform_edt(mask).to_host()
    print("depth at (14, 14):", edt[14 * side + 14], "(radius 8)")
    print("depth at (32, 34):", edt[32 * side + 34], "(radius 6)")

    # 4. Binary erosion removes one outer ring of pixels
    var eroded = binary_erosion(mask).to_host()
    print("foreground pixels after one erosion:", count_fg(eroded))

    # 5. Cubic B-spline zoom to 2x resolution (96 x 96)
    var big = zoom(img, 2.0)
    print("zoomed shape:", big.dim_at(0), "x", big.dim_at(1))
```

Every operation above also has a `gpu=True` spelling for device-resident images.

## Data interchange (`numax.io`)

`numax.io` reads and writes standard scientific file formats with zero Python runtime dependency:

| Format | Functions | Notes |
|---|---|---|
| NumPy `.npy` | `numpy.save(tensor, path)`, `numpy.load[dtype, *dims](path)` | Byte-compatible with `np.save` / `np.load`; validates header `descr` and shape at load time |
| NumPy `.npz` archives | `savez`, `loadz`, `NpzArchive`, `NpzFile` | Multi-array archives readable directly by `np.load` |
| Delimited text / CSV | `savetxt`, `loadtxt`, `loadtxt_1d` | Configurable delimiter and formatting |
| Native `NMX1` binary | `nmx.save`, `nmx.load` | Lightweight νMAX binary framing without Python header literals |

## Byte-identical `.npy` round trips without Python

**Source:** [`examples/basic/npy_interop.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/npy_interop.mojo)
**Run:** `pixi run example-npy-interop`

`numax.io.numpy` parses and writes the `.npy` v1.0 binary format directly in Mojo, with no Python interpreter or NumPy installation required. Because `dtype` and `dims` are compile-time parameters on `numpy.load`, loading a file with a mismatched dtype or shape raises immediately instead of silently misinterpreting bytes:

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.io import numpy

comptime N_ROWS = 2
comptime N_COLS = 3


def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Write and reload a (2, 3) float32 tensor bit-for-bit
    var storage = List[Scalar[DType.float32]](capacity=N_ROWS * N_COLS)
    for i in range(N_ROWS * N_COLS):
        storage.append(Scalar[DType.float32](Float64(i) * 0.5 - 1.0))
    var xs = Static[DType.float32, N_ROWS, N_COLS](storage^, ctx)

    var f32_path = String("/tmp/numax_example_f32.npy")
    numpy.save(xs, f32_path)
    var loaded = numpy.load[DType.float32, N_ROWS, N_COLS](f32_path, ctx=ctx)

    var orig = xs.to_host()
    var vals = loaded.to_host()
    var identical = True
    for i in range(N_ROWS * N_COLS):
        if vals[i].to_bits() != orig[i].to_bits():
            identical = False
    print("bit-identical float32 round trip:", identical)

    # 2. Works across float64 and int32 (matching NumPy's '<f8' and '<i4' descr headers)
    var i32_path = String("/tmp/numax_example_i32.npy")
    numpy.save(Static[DType.int32, 2, 2]([0, 1, 4, 9], ctx), i32_path)
    var i32_back = numpy.load[DType.int32, 2, 2](i32_path, ctx=ctx)
    print("reloaded int32:", i32_back)

    # 3. Typed load: mismatched dtype or shape raises cleanly
    try:
        _ = numpy.load[DType.int32, N_ROWS, N_COLS](f32_path, ctx=ctx)
    except e:
        print("wrong dtype rejected:", e)

    try:
        _ = numpy.load[DType.float32, 6](f32_path, ctx=ctx)
    except e:
        print("wrong shape rejected:", e)
```

To see a live round trip against real NumPy (`np.save` $\to$ `numax.io.numpy.load` $\to$ `cholesky` $\to$ `numpy.save` $\to$ `np.load`) plus `Dual` determinant differentiation, see [Crossing between NumPy, `Tensor`, and `Dual` Cholesky](linear-algebra.md#crossing-between-numpy-tensor-and-dual-cholesky) (`examples/intermediate/npy_to_cholesky.mojo`).
