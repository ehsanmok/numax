"""Spectral estimation over `numax.core.tensor.Tensor`: `periodogram`,
`welch`, `spectrogram`, `stft` and the analytic signal `hilbert`, with
`scipy.signal`'s conventions.

**This module is tier 2**, like the rest of `numax.signal` over `Tensor`,
and it is the part that most wants the `Tensor` tier: a spectral estimate
frames a long recording into many short segments and transforms every one
of them, which is exactly the batched shape `numax.fft`'s lane engine runs
as one set of launches. Nothing here touches the host between the framing
and the power, except to build the window.

## One framing, four estimators

Every estimator here is the same three steps with different bookkeeping.
Frame: one launch writes the `frames x nperseg` matrix of segments, each
segment gathered from the signal at its offset, mean-removed when the
estimator detrends, and multiplied by the window. Transform: `_dft` along
the rows -- `frames` transforms of length `nperseg` at once, radix-2 or
Bluestein as the segment length decides. Project: one launch takes the
one-sided spectrum and scales it -- power per unit frequency averaged over
frames for `welch`, per frame for `spectrogram`, the complex values for
`stft`. `periodogram` is `welch` with one frame the length of the signal.

## SciPy's conventions, kept

`scaling="density"` divides by `fs * sum(w^2)` and `"spectrum"` by
`sum(w)^2`; the one-sided spectrum doubles every bin but DC and, for an
even segment, Nyquist. `welch` and `spectrogram` remove each segment's
mean (`detrend="constant"`); `stft` does not, pads `nperseg / 2` zeros at
both ends (`boundary="zeros"`), extends to a whole number of steps
(`padded=True`) and scales by `sum(w)` (`scaling="spectrum"`). The windows
are `get_window`'s periodic ones, as SciPy's are. `noverlap` defaults to
`nperseg // 2` for `welch` and `stft` and `nperseg // 8` for
`spectrogram`, which are SciPy's defaults too. Frame counts and bin counts
are compile-time because they shape the result tensors; `noverlap`'s range
is a `comptime assert` rather than a `where` clause because its default is
`nperseg // 2`, which the `where` prover cannot evaluate.

## The MAX gate

Nothing: MAX has no spectral estimation, and its only transform is the
inverse real one `numax.fft` records. **Extend** on numax's own engine.

## What is not here

The `"psd"`/`"complex"` modes of `spectrogram` other than PSD,
`average="median"`, `nfft` padding and the `return_onesided=False`
two-sided spectra wait on a caller. `csd`, `coherence` and `istft` are
here now.
"""

from numax.core._repr import write_struct
from layout import Coord, coord_to_index_list
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import _canonical, _same_order, Static, zeros
from ..fft.fft import Spectrum, _as_matrix, _dft, fft, ifft, irfft
from .windows import get_window


def _frame_count(n: Int, nperseg: Int, noverlap: Int) -> Int:
    """How many `nperseg`-long segments at hop `nperseg - noverlap` fit in
    `n` samples; evaluated at compile time for the result types."""
    return (n - nperseg) // (nperseg - noverlap) + 1


def _padded_length(n: Int, nperseg: Int, step: Int) -> Int:
    """`stft`'s extended length: `nperseg / 2` zeros at each end, then
    enough more to make the last frame land on a whole step."""
    var extended = n + 2 * (nperseg // 2)
    var remainder = (extended - nperseg) % step
    return extended if remainder == 0 else extended + step - remainder


def _framed[
    A: TensorLike,
    B: TensorLike,
    step: Int,
    frames: Int,
    gpu: Bool,
](x: A, window: B, offset: Int, detrend: Bool) raises -> Spectrum[
    A.dtype, frames, dim[B, 0]
] where (
    A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
):
    """Frame, detrend and window, then transform every frame: the spectrum
    of segment `f` in row `f`.

    Segment `f` starts at sample `f * step - offset`; samples outside the
    signal read as zero, which is how `stft`'s boundary padding is spelled.
    Detrending needs each frame's mean before the frame is written, so it
    is one launch over the frames ahead of the launch over the elements.
    """
    comptime n = dim[A, 0]
    comptime nperseg = dim[B, 0]
    var ctx = x.context()
    var xs = x.tile()
    var means = Static[A.dtype, frames]._uninitialized(ctx)
    var ms = means.tile()
    var shift = offset

    @always_inline
    def frame_mean[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var ms, var shift}:
        var f = coord_to_index_list(coord)[0]
        var total = Scalar[A.dtype](0)
        for j in range(nperseg):
            var src = f * step + j - shift
            if src >= 0 and src < n:
                total += xs[Coord(src)]
        ms.store[1](Coord(f), total / Scalar[A.dtype](nperseg))

    if detrend:
        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            frame_mean, Coord(frames), ctx
        )

    var re = Static[A.dtype, frames, nperseg]._uninitialized(ctx)
    var im = Static[A.dtype, frames, nperseg]._uninitialized(ctx)
    var rs = re.tile()
    var ims = im.tile()
    var ws = window.tile_as[A.dtype]()
    var remove_mean = detrend

    @always_inline
    def gather[
        w: Int, alignment: Int = 1
    ](coord: Coord) {
        var xs, var ms, var ws, var rs, var ims, var shift, var remove_mean
    }:
        var idx = coord_to_index_list(coord)
        var f = idx[0]
        var j = idx[1]
        var src = f * step + j - shift
        var sample = Scalar[A.dtype](0)
        if src >= 0 and src < n:
            sample = xs[Coord(src)]
        if remove_mean:
            sample -= ms[Coord(f)]
        rs.store[1](Coord(f, j), sample * ws[Coord(j)])
        ims.store[1](Coord(f, j), Scalar[A.dtype](0))

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        gather, Coord(frames, nperseg), ctx
    )

    var out_re = Static[A.dtype, frames, nperseg]._uninitialized(ctx)
    var out_im = Static[A.dtype, frames, nperseg]._uninitialized(ctx)
    _dft[dtype=A.dtype, batch=frames, n=nperseg, gpu=gpu, inverse=False](
        _as_matrix[rows=frames, cols=nperseg](re),
        _as_matrix[rows=frames, cols=nperseg](im),
        _as_matrix[rows=frames, cols=nperseg](out_re),
        _as_matrix[rows=frames, cols=nperseg](out_im),
        ctx,
    )
    _ = means^
    _ = re^
    _ = im^
    return (out_re^, out_im^)


@always_inline
def _one_sided_factor(k: Int, nperseg: Int) -> Int:
    """SciPy's one-sided doubling: every bin but DC, and but Nyquist when
    the segment is even. An `Int`, cast to the working dtype at the call,
    because a `Float64` here would put a `double` inside a device kernel
    and Metal rejects that."""
    if k == 0:
        return 1
    if nperseg % 2 == 0 and k == nperseg // 2:
        return 1
    return 2


def _window_sums[
    T: TensorLike,
](window: T) raises -> Tuple[Float64, Float64] where (
    T.LayoutType.rank == 1 and T.LayoutType.all_dims_known and is_row_major[T]
):
    """`sum(w)` and `sum(w^2)`, the two normalizations."""
    comptime nperseg = dim[T, 0]
    var ws = window.to_host()
    var total = 0.0
    var squares = 0.0
    for j in range(nperseg):
        var v = Float64(ws[j])
        total += v
        squares += v * v
    return (total, squares)


def _frequencies[
    dtype: DType, nperseg: Int
](ctx: DeviceContext, fs: Float64) raises -> Static[dtype, nperseg // 2 + 1]:
    """`k * fs / nperseg` for the one-sided bins."""
    var values = List[Scalar[dtype]](capacity=nperseg // 2 + 1)
    for k in range(nperseg // 2 + 1):
        values.append(Scalar[dtype](Float64(k) * fs / Float64(nperseg)))
    return Static[dtype, nperseg // 2 + 1](values^, ctx)


def _times[
    dtype: DType, frames: Int
](ctx: DeviceContext, first: Float64, step: Int, fs: Float64) raises -> Static[
    dtype, frames
]:
    """`(first + f * step) / fs`: the center of each frame in seconds."""
    var values = List[Scalar[dtype]](capacity=frames)
    for f in range(frames):
        values.append(Scalar[dtype]((first + Float64(f * step)) / fs))
    return Static[dtype, frames](values^, ctx)


struct Periodogram[dtype: DType, keep: Int](Movable, Writable):
    """What `periodogram` and `welch` return: the one-sided frequency grid
    and the power spectral density on it, `scipy.signal.welch`'s `(f,
    Pxx)` as a struct rather than a tuple -- a `Tuple` of two `Tensor`s
    cannot be destructured in Mojo 1.0."""

    var frequencies: Static[Self.dtype, Self.keep]
    var power: Static[Self.dtype, Self.keep]

    def __init__(
        out self,
        var frequencies: Static[Self.dtype, Self.keep],
        var power: Static[Self.dtype, Self.keep],
    ):
        self.frequencies = frequencies^
        self.power = power^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct Spectrogram[dtype: DType, keep: Int, frames: Int](Movable, Writable):
    """What `spectrogram` returns: `scipy.signal.spectrogram`'s `(f, t,
    Sxx)`, with `power` in SciPy's `(frequencies, times)` orientation."""

    var frequencies: Static[Self.dtype, Self.keep]
    var times: Static[Self.dtype, Self.frames]
    var power: Static[Self.dtype, Self.keep, Self.frames]

    def __init__(
        out self,
        var frequencies: Static[Self.dtype, Self.keep],
        var times: Static[Self.dtype, Self.frames],
        var power: Static[Self.dtype, Self.keep, Self.frames],
    ):
        self.frequencies = frequencies^
        self.times = times^
        self.power = power^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct STFT[dtype: DType, keep: Int, frames: Int](Movable, Writable):
    """What `stft` returns: `scipy.signal.stft`'s `(f, t, Zxx)`, the complex
    `Zxx` as a real/imaginary pair in `(frequencies, times)` orientation,
    since a `dtype`-monomorphic tensor holds no `Complex`."""

    var frequencies: Static[Self.dtype, Self.keep]
    var times: Static[Self.dtype, Self.frames]
    var real: Static[Self.dtype, Self.keep, Self.frames]
    var imag: Static[Self.dtype, Self.keep, Self.frames]

    def __init__(
        out self,
        var frequencies: Static[Self.dtype, Self.keep],
        var times: Static[Self.dtype, Self.frames],
        var real: Static[Self.dtype, Self.keep, Self.frames],
        var imag: Static[Self.dtype, Self.keep, Self.frames],
    ):
        self.frequencies = frequencies^
        self.times = times^
        self.real = real^
        self.imag = imag^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _averaged_power[
    dtype: DType, frames: Int, nperseg: Int, gpu: Bool
](
    var spectra: Spectrum[dtype, frames, nperseg], scale: Float64
) raises -> Static[dtype, nperseg // 2 + 1]:
    """`scale * mean_f |X[f, k]|^2`, one-sided, one lane per bin."""
    comptime keep = nperseg // 2 + 1
    var ctx = spectra[0].context()
    var out = Static[dtype, keep]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var re = spectra[0].tile().as_unsafe_any_origin()
    var im = spectra[1].tile().as_unsafe_any_origin()
    var ys = out.tile()
    var factor = Scalar[dtype](scale / Float64(frames))

    @always_inline
    def lane[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var re, var im, var ys, var factor}:
        var k = coord_to_index_list(coord)[0]
        var total = Scalar[dtype](0)
        for f in range(frames):
            var a = re[Coord(f, k)]
            var b = im[Coord(f, k)]
            total += a * a + b * b
        var doubled = Scalar[dtype](_one_sided_factor(k, nperseg))
        ys.store[1](Coord(k), total * factor * doubled)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        lane, Coord(keep), ctx
    )
    ctx.synchronize()
    _ = spectra^
    return out^


def periodogram[
    T: TensorLike,
    gpu: Bool = False,
](
    x: T,
    fs: Float64 = 1.0,
    window: StaticString = "boxcar",
    scaling: StaticString = "density",
) raises -> Periodogram[T.dtype, dim[T, 0] // 2 + 1] where (
    (T.dtype.is_floating_point() and dim[T, 0] > 1 and dim[T, 0] > 0)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
    and is_row_major[T]
):
    """The power spectral density of `x` from one transform of the whole
    signal, mean removed, windowed by `window` (a rectangle by default).
    `scipy.signal.periodogram(x, fs, window, detrend="constant",
    scaling)`.

    `scaling="density"` is power per unit frequency (`V^2/Hz`, dividing by
    `fs * sum(w^2)`); `"spectrum"` is power per bin (dividing by
    `sum(w)^2`). One frame of `welch` -- the estimator with the least bias
    and the most variance, which averaging over frames trades the other
    way.

    Parameters:
        T: Rank-1, row-major, static-length floating-point tensor type.
        gpu: Run the framing, transforms and projection on the device
            holding `x` when `True`; host kernels when `False`.

    Args:
        x: Signal of length `n`, at least 2.
        fs: Sampling frequency, which scales the frequency grid and the
            density.
        window: `get_window` name of the (periodic) window; `"boxcar"` by
            default.
        scaling: `"density"` for `V^2/Hz` or `"spectrum"` for `V^2` per
            bin.

    Returns:
        A `Periodogram` of `n // 2 + 1` one-sided frequencies and powers on
        `x`'s device.

    Raises:
        If `scaling` or `window` is not recognized, or a device operation
        fails.
    """
    comptime n = dim[T, 0]
    if not (scaling == "density" or scaling == "spectrum"):
        raise Error(
            "periodogram: unknown scaling '",
            scaling,
            "'; expected 'density' or 'spectrum'",
        )
    var ctx = x.context()
    var win = get_window[dtype=T.dtype, n=n](window, ctx=ctx)
    var sums = _window_sums(win)
    var scale = 1.0 / (fs * sums[1]) if scaling == "density" else 1.0 / (
        sums[0] * sums[0]
    )
    var spectra = _framed[step=1, frames=1, gpu=gpu](x, win, 0, True)
    var power = _averaged_power[gpu=gpu](spectra^, scale)
    return Periodogram[T.dtype, n // 2 + 1](
        _frequencies[dtype=T.dtype, nperseg=n](ctx, fs), power^
    )


def welch[
    T: TensorLike,
    nperseg: Int,
    noverlap: Int = nperseg // 2,
    gpu: Bool = False,
](
    x: T,
    fs: Float64 = 1.0,
    window: StaticString = "hann",
    detrend: Bool = True,
    scaling: StaticString = "density",
) raises -> Periodogram[T.dtype, nperseg // 2 + 1] where (
    (
        T.dtype.is_floating_point()
        and dim[T, 0] >= nperseg
        and nperseg > 1
        and nperseg > 0
    )
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Welch's power spectral density: the signal in `nperseg`-long frames
    overlapping by `noverlap`, each mean-removed (`detrend`), windowed and
    transformed, the periodograms averaged. `scipy.signal.welch(x, fs,
    window, nperseg, noverlap, detrend, scaling)`.

    Hann and half overlap by default, SciPy's choice and the usual one: the
    window's sidelobes keep leakage down and half overlap recovers the
    samples the window's taper discounts. `frames` transforms as one batch
    on the lane engine; `noverlap` is a parameter because the frame count
    shapes the work. `scaling` as for `periodogram`.

    Parameters:
        T: Rank-1, static-length floating-point tensor type, of length at
            least `nperseg`.
        nperseg: Frame length, at least 2.
        noverlap: Samples shared by consecutive frames, in `[0, nperseg)`;
            half a frame by default.
        gpu: Run the framing, transforms and projection on the device
            holding `x` when `True`; host kernels when `False`.

    Args:
        x: Signal to estimate.
        fs: Sampling frequency, which scales the frequency grid and the
            density.
        window: `get_window` name of the (periodic) window.
        detrend: Remove each frame's mean before windowing when `True`.
        scaling: `"density"` for `V^2/Hz` or `"spectrum"` for `V^2` per
            bin.

    Returns:
        A `Periodogram` of `nperseg // 2 + 1` one-sided frequencies and the
        frame-averaged powers on `x`'s device.

    Raises:
        If `scaling` or `window` is not recognized, or a device operation
        fails.
    """
    comptime n = dim[T, 0]
    if not (scaling == "density" or scaling == "spectrum"):
        raise Error(
            "welch: unknown scaling '",
            scaling,
            "'; expected 'density' or 'spectrum'",
        )
    comptime assert (
        noverlap >= 0 and noverlap < nperseg
    ), "noverlap must lie in [0, nperseg)"
    comptime step = nperseg - noverlap
    comptime frames = _frame_count(n, nperseg, noverlap)
    var ctx = x.context()
    var win = get_window[dtype=T.dtype, n=nperseg](window, ctx=ctx)
    var sums = _window_sums(win)
    var scale = 1.0 / (fs * sums[1]) if scaling == "density" else 1.0 / (
        sums[0] * sums[0]
    )
    var spectra = _framed[step=step, frames=frames, gpu=gpu](x, win, 0, detrend)
    var power = _averaged_power[gpu=gpu](spectra^, scale)
    return Periodogram[T.dtype, nperseg // 2 + 1](
        _frequencies[dtype=T.dtype, nperseg=nperseg](ctx, fs), power^
    )


def spectrogram[
    T: TensorLike,
    nperseg: Int,
    noverlap: Int = nperseg // 8,
    gpu: Bool = False,
](
    x: T,
    fs: Float64 = 1.0,
    window: StaticString = "hann",
    detrend: Bool = True,
    scaling: StaticString = "density",
) raises -> Spectrogram[
    T.dtype, nperseg // 2 + 1, _frame_count(dim[T, 0], nperseg, noverlap)
] where (
    (
        T.dtype.is_floating_point()
        and dim[T, 0] >= nperseg
        and nperseg > 1
        and nperseg > 0
    )
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """The power spectral density of every frame, unaveraged: `welch`'s
    frames laid out in time. `scipy.signal.spectrogram(x, fs, window,
    nperseg, noverlap, detrend, scaling, mode="psd")`.

    `power[k, f]` is bin `k` of frame `f`, whose center is `times[f] =
    (nperseg / 2 + f * step) / fs`. SciPy's default `noverlap` here is
    `nperseg // 8`, an eighth rather than `welch`'s half, and its default
    window is a Tukey taper this module does not have -- pass `"hann"` (the
    default here) or any `get_window` name.

    Parameters:
        T: Rank-1, static-length floating-point tensor type, of length at
            least `nperseg`.
        nperseg: Frame length, at least 2.
        noverlap: Samples shared by consecutive frames, in `[0, nperseg)`;
            an eighth of a frame by default.
        gpu: Run the framing, transforms and projection on the device
            holding `x` when `True`; host kernels when `False`.

    Args:
        x: Signal to analyze.
        fs: Sampling frequency, which scales the frequency and time grids
            and the density.
        window: `get_window` name of the (periodic) window.
        detrend: Remove each frame's mean before windowing when `True`.
        scaling: `"density"` for `V^2/Hz` or `"spectrum"` for `V^2` per
            bin.

    Returns:
        A `Spectrogram` with `nperseg // 2 + 1` frequencies, one time per
        frame, and the `(frequencies, frames)` power matrix.

    Raises:
        If `scaling` or `window` is not recognized, or a device operation
        fails.
    """
    comptime n = dim[T, 0]
    if not (scaling == "density" or scaling == "spectrum"):
        raise Error(
            "spectrogram: unknown scaling '",
            scaling,
            "'; expected 'density' or 'spectrum'",
        )
    comptime assert (
        noverlap >= 0 and noverlap < nperseg
    ), "noverlap must lie in [0, nperseg)"
    comptime step = nperseg - noverlap
    comptime frames = _frame_count(n, nperseg, noverlap)
    comptime keep = nperseg // 2 + 1
    var ctx = x.context()
    var win = get_window[dtype=T.dtype, n=nperseg](window, ctx=ctx)
    var sums = _window_sums(win)
    var scale = 1.0 / (fs * sums[1]) if scaling == "density" else 1.0 / (
        sums[0] * sums[0]
    )
    var spectra = _framed[step=step, frames=frames, gpu=gpu](x, win, 0, detrend)

    var power = Static[T.dtype, keep, frames]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var re = spectra[0].tile().as_unsafe_any_origin()
    var im = spectra[1].tile().as_unsafe_any_origin()
    var ps = power.tile()
    var factor = Scalar[T.dtype](scale)

    @always_inline
    def lane[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var re, var im, var ps, var factor}:
        var idx = coord_to_index_list(coord)
        var k = idx[0]
        var f = idx[1]
        var a = re[Coord(f, k)]
        var b = im[Coord(f, k)]
        var doubled = Scalar[T.dtype](_one_sided_factor(k, nperseg))
        ps.store[1](Coord(k, f), (a * a + b * b) * factor * doubled)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        lane, Coord(keep, frames), ctx
    )
    ctx.synchronize()
    _ = spectra^
    return Spectrogram[T.dtype, keep, frames](
        _frequencies[dtype=T.dtype, nperseg=nperseg](ctx, fs),
        _times[dtype=T.dtype, frames=frames](
            ctx, Float64(nperseg // 2), step, fs
        ),
        power^,
    )


def stft[
    T: TensorLike,
    nperseg: Int,
    noverlap: Int = nperseg // 2,
    gpu: Bool = False,
](x: T, fs: Float64 = 1.0, window: StaticString = "hann") raises -> STFT[
    T.dtype,
    nperseg // 2 + 1,
    _frame_count(
        _padded_length(dim[T, 0], nperseg, nperseg - noverlap),
        nperseg,
        noverlap,
    ),
] where (
    (
        T.dtype.is_floating_point()
        and dim[T, 0] >= 1
        and nperseg > 1
        and nperseg > 0
    )
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
    and is_row_major[T]
):
    """The short-time Fourier transform: the complex one-sided spectrum of
    every frame, in `(frequencies, times)` orientation.
    `scipy.signal.stft(x, fs, window, nperseg, noverlap, boundary="zeros",
    padded=True, scaling="spectrum")`.

    SciPy's legacy `stft` defaults exactly: `nperseg // 2` zeros are added
    at both ends so the first frame is centered on the first sample, the
    signal is extended to a whole number of hops, no detrending, and every
    value is divided by `sum(w)` so a pure tone reads its amplitude. The
    time of frame `f` is `f * step / fs`. Every frame is one row of one
    batched transform.

    Parameters:
        T: Rank-1, row-major, static-length floating-point tensor type.
        nperseg: Frame length, at least 2.
        noverlap: Samples shared by consecutive frames, in `[0, nperseg)`;
            half a frame by default.
        gpu: Run the framing, transforms and projection on the device
            holding `x` when `True`; host kernels when `False`.

    Args:
        x: Signal to transform, of length at least 1.
        fs: Sampling frequency, which scales the frequency and time grids.
        window: `get_window` name of the (periodic) window.

    Returns:
        An `STFT` with `nperseg // 2 + 1` frequencies, one time per frame
        of the zero-padded signal, and the real and imaginary
        `(frequencies, frames)` matrices scaled by `1 / sum(w)`.

    Raises:
        If `window` is not recognized, or a device operation fails.
    """
    comptime n = dim[T, 0]
    comptime assert (
        noverlap >= 0 and noverlap < nperseg
    ), "noverlap must lie in [0, nperseg)"
    comptime step = nperseg - noverlap
    comptime extended = _padded_length(n, nperseg, step)
    comptime frames = _frame_count(extended, nperseg, noverlap)
    comptime keep = nperseg // 2 + 1
    var ctx = x.context()
    var win = get_window[dtype=T.dtype, n=nperseg](window, ctx=ctx)
    var sums = _window_sums(win)
    var spectra = _framed[step=step, frames=frames, gpu=gpu](
        x, win, nperseg // 2, False
    )

    var real = Static[T.dtype, keep, frames]._uninitialized(ctx)
    var imag = Static[T.dtype, keep, frames]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var re = spectra[0].tile().as_unsafe_any_origin()
    var im = spectra[1].tile().as_unsafe_any_origin()
    var rs = real.tile()
    var ims = imag.tile()
    var factor = Scalar[T.dtype](1.0 / sums[0])

    @always_inline
    def lane[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var re, var im, var rs, var ims, var factor}:
        var idx = coord_to_index_list(coord)
        var k = idx[0]
        var f = idx[1]
        rs.store[1](Coord(k, f), re[Coord(f, k)] * factor)
        ims.store[1](Coord(k, f), im[Coord(f, k)] * factor)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        lane, Coord(keep, frames), ctx
    )
    ctx.synchronize()
    _ = spectra^
    return STFT[T.dtype, keep, frames](
        _frequencies[dtype=T.dtype, nperseg=nperseg](ctx, fs),
        _times[dtype=T.dtype, frames=frames](ctx, 0.0, step, fs),
        real^,
        imag^,
    )


struct CrossSpectrum[dtype: DType, keep: Int](Movable, Writable):
    """What `csd` returns: `scipy.signal.csd`'s `(f, Pxy)`, with the
    complex `Pxy` as a real/imaginary pair because a `dtype`-monomorphic
    tensor holds no `Complex` -- the same split `STFT` makes.

    Unlike `Periodogram`'s `power`, this is genuinely complex: the phase of
    `Pxy[k]` is the average phase lead of `x` over `y` at that frequency,
    which is the reason to compute a cross spectrum at all.
    """

    var frequencies: Static[Self.dtype, Self.keep]
    var real: Static[Self.dtype, Self.keep]
    var imag: Static[Self.dtype, Self.keep]

    def __init__(
        out self,
        var frequencies: Static[Self.dtype, Self.keep],
        var real: Static[Self.dtype, Self.keep],
        var imag: Static[Self.dtype, Self.keep],
    ):
        self.frequencies = frequencies^
        self.real = real^
        self.imag = imag^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def csd[
    A: TensorLike,
    B: TensorLike,
    nperseg: Int,
    noverlap: Int = nperseg // 2,
    gpu: Bool = False,
](
    x: A,
    y: B,
    fs: Float64 = 1.0,
    window: StaticString = "hann",
    detrend: Bool = True,
    scaling: StaticString = "density",
) raises -> CrossSpectrum[A.dtype, nperseg // 2 + 1] where (
    (
        A.dtype.is_floating_point()
        and dim[A, 0] >= nperseg
        and nperseg > 1
        and nperseg > 0
    )
    and A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """The cross power spectral density of `x` and `y` by Welch's method.
    `scipy.signal.csd(x, y, fs, window, nperseg, noverlap, detrend,
    scaling)`.

    `welch` with `X conj(Y)` in place of `|X|^2`, so every default and
    every scaling convention is that routine's, and `csd(x, x)` is
    `welch(x)` with a zero imaginary part -- an identity the tests check
    rather than an approximation.

    Both signals must be the same length, which is the type's job here.
    SciPy broadcasts unequal lengths by truncating; that silent truncation
    is worth not having.
    """
    comptime n = dim[A, 0]
    if not (scaling == "density" or scaling == "spectrum"):
        raise Error(
            "csd: unknown scaling '",
            scaling,
            "'; expected 'density' or 'spectrum'",
        )
    comptime assert (
        noverlap >= 0 and noverlap < nperseg
    ), "noverlap must lie in [0, nperseg)"
    comptime step = nperseg - noverlap
    comptime frames = _frame_count(n, nperseg, noverlap)
    var ctx = x.context()
    var win = get_window[dtype=A.dtype, n=nperseg](window, ctx=ctx)
    var sums = _window_sums(win)
    var scale = 1.0 / (fs * sums[1]) if scaling == "density" else 1.0 / (
        sums[0] * sums[0]
    )
    comptime keep = nperseg // 2 + 1
    var xf = _framed[step=step, frames=frames, gpu=gpu](x, win, 0, detrend)
    var yf = _framed[step=step, frames=frames, gpu=gpu](
        _canonical[n, dtype=A.dtype](y), win, 0, detrend
    )

    # `scale * mean_f X[f, k] conj(Y[f, k])`, one lane per bin. Inline
    # rather than a helper returning a `Spectrum`: moving one tensor out of
    # a `Tuple` element is not something Mojo 1.0 allows, and the two
    # destinations have to be built here anyway.
    var out_re = Static[A.dtype, keep]._uninitialized(ctx)
    var out_im = Static[A.dtype, keep]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var xr = xf[0].tile().as_unsafe_any_origin()
    var xi = xf[1].tile().as_unsafe_any_origin()
    var yr = yf[0].tile().as_unsafe_any_origin()
    var yi = yf[1].tile().as_unsafe_any_origin()
    var rs = out_re.tile()
    var ims = out_im.tile()
    var factor = Scalar[A.dtype](scale / Float64(frames))

    @always_inline
    def lane[
        w: Int, alignment: Int = 1
    ](coord: Coord) {
        var xr, var xi, var yr, var yi, var rs, var ims, var factor
    }:
        var k = coord_to_index_list(coord)[0]
        var acc_re = Scalar[A.dtype](0)
        var acc_im = Scalar[A.dtype](0)
        for f in range(frames):
            var a = xr[Coord(f, k)]
            var b = xi[Coord(f, k)]
            var c = yr[Coord(f, k)]
            var d = yi[Coord(f, k)]
            # (a + bi) * conj(c + di) = (ac + bd) + (bc - ad)i
            acc_re += a * c + b * d
            acc_im += b * c - a * d
        var doubled = Scalar[A.dtype](_one_sided_factor(k, nperseg))
        rs.store[1](Coord(k), acc_re * factor * doubled)
        ims.store[1](Coord(k), acc_im * factor * doubled)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        lane, Coord(keep), ctx
    )
    ctx.synchronize()
    _ = xf^
    _ = yf^
    return CrossSpectrum[A.dtype, keep](
        _frequencies[dtype=A.dtype, nperseg=nperseg](ctx, fs), out_re^, out_im^
    )


def coherence[
    A: TensorLike,
    B: TensorLike,
    nperseg: Int,
    noverlap: Int = nperseg // 2,
    gpu: Bool = False,
](
    x: A,
    y: B,
    fs: Float64 = 1.0,
    window: StaticString = "hann",
    detrend: Bool = True,
) raises -> Periodogram[A.dtype, nperseg // 2 + 1] where (
    (
        A.dtype.is_floating_point()
        and dim[A, 0] >= nperseg
        and nperseg > 1
        and nperseg > 0
    )
    and A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """The magnitude-squared coherence of `x` and `y`:
    `|Pxy|^2 / (Pxx Pyy)`, in `[0, 1]`. `scipy.signal.coherence(x, y, fs,
    window, nperseg, noverlap, detrend)`.

    How much of `y` at each frequency is linearly explained by `x`. Read it
    as a correlation per bin rather than as a power: `1` means a fixed gain
    and phase between the two at that frequency, `0` means none.

    Returns a `Periodogram`, whose `power` field holds the coherence rather
    than a power -- reusing the struct because its shape is exactly
    `(frequencies, one value per bin)` and a second identical type would
    say nothing.

    **The scaling cancels.** `Pxy`, `Pxx` and `Pyy` all carry the same
    factor, and the ratio drops it, which is why there is no `scaling`
    parameter here when `csd` and `welch` both have one.

    One frame gives a coherence of exactly `1` at every bin -- with a
    single periodogram the ratio is an identity, not an estimate -- so
    `nperseg` well below `n` is the point, as it is in SciPy.
    """
    comptime n = dim[A, 0]
    comptime assert (
        noverlap >= 0 and noverlap < nperseg
    ), "noverlap must lie in [0, nperseg)"
    comptime keep = nperseg // 2 + 1
    comptime step = nperseg - noverlap
    comptime frames = _frame_count(n, nperseg, noverlap)
    var ctx = x.context()
    var win = get_window[dtype=A.dtype, n=nperseg](window, ctx=ctx)

    # Two framings, not four: all three spectra come out of one lane pass,
    # since the ratio needs them at the same bin at the same time anyway.
    var xf = _framed[step=step, frames=frames, gpu=gpu](x, win, 0, detrend)
    var yf = _framed[step=step, frames=frames, gpu=gpu](
        _canonical[n, dtype=A.dtype](y), win, 0, detrend
    )

    var out = Static[A.dtype, keep]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var xr = xf[0].tile().as_unsafe_any_origin()
    var xi = xf[1].tile().as_unsafe_any_origin()
    var yr = yf[0].tile().as_unsafe_any_origin()
    var yi = yf[1].tile().as_unsafe_any_origin()
    var cs = out.tile()

    @always_inline
    def lane[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var xr, var xi, var yr, var yi, var cs}:
        var k = coord_to_index_list(coord)[0]
        var cross_re = Scalar[A.dtype](0)
        var cross_im = Scalar[A.dtype](0)
        var pxx = Scalar[A.dtype](0)
        var pyy = Scalar[A.dtype](0)
        for f in range(frames):
            var a = xr[Coord(f, k)]
            var b = xi[Coord(f, k)]
            var c = yr[Coord(f, k)]
            var d = yi[Coord(f, k)]
            cross_re += a * c + b * d
            cross_im += b * c - a * d
            pxx += a * a + b * b
            pyy += c * c + d * d
        # Every scaling factor, including the one-sided doubling and the
        # 1/frames, is common to the three and cancels in the ratio.
        var numerator = cross_re * cross_re + cross_im * cross_im
        var denominator = pxx * pyy
        # A bin with no power in either signal has no coherence to report;
        # SciPy leaves a NaN there, and zero is the reading that composes.
        var value = Scalar[A.dtype](0)
        if denominator > Scalar[A.dtype](0):
            value = numerator / denominator
        cs.store[1](Coord(k), value)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        lane, Coord(keep), ctx
    )
    ctx.synchronize()
    _ = xf^
    _ = yf^

    return Periodogram[A.dtype, keep](
        _frequencies[dtype=A.dtype, nperseg=nperseg](ctx, fs), out^
    )


def _istft_device[
    keep: Int,
    frames: Int,
    nperseg: Int,
    step: Int,
    trim: Int,
    out_n: Int,
    dtype: DType,
](
    mut spectra: STFT[dtype, keep, frames],
    win: Static[dtype, nperseg],
    gain: Float64,
    ctx: DeviceContext,
) raises -> Static[dtype, out_n] where (
    dtype.is_floating_point() and nperseg > 0
):
    """`istft`'s overlap-add on the device. The frame loop stays on the
    host, as control flow; each frame is a device gather of its spectrum
    column, a device `irfft`, and one launch adding the windowed frame and
    the squared window into two accumulators. One last launch divides and
    trims."""
    comptime padded = nperseg + (frames - 1) * step
    var acc = Static[dtype, padded](ctx)
    var weight = Static[dtype, padded](ctx)
    var ap = acc.tile()
    var wp = weight.tile()
    var tp = win.tile().as_unsafe_any_origin()
    var rp = spectra.real.tile().as_unsafe_any_origin()
    var ip = spectra.imag.tile().as_unsafe_any_origin()
    var scale = Scalar[dtype](gain)
    for f in range(frames):
        var col_re = Static[dtype, keep]._uninitialized(ctx)
        var col_im = Static[dtype, keep]._uninitialized(ctx)
        var cre = col_re.tile().as_unsafe_any_origin()
        var cim = col_im.tile().as_unsafe_any_origin()

        @always_inline
        def column[
            width: Int, alignment: Int = 1
        ](coord: Coord) {var rp, var ip, var cre, var cim, var f, var scale}:
            var k = coord_to_index_list(coord)[0]
            cre.store[1](
                coord, rp.unsafe_ptr()[unsafe_offset=k * frames + f] * scale
            )
            cim.store[1](
                coord, ip.unsafe_ptr()[unsafe_offset=k * frames + f] * scale
            )

        elementwise[simd_width=1, target="gpu"](column, Coord(keep), ctx)
        var spectrum: Spectrum[dtype, keep] = (col_re^, col_im^)
        var frame = irfft[gpu=True, n=nperseg](spectrum^)
        var fp = frame.tile().as_unsafe_any_origin()
        var base = f * step

        @always_inline
        def add[
            width: Int, alignment: Int = 1
        ](coord: Coord) {var ap, var wp, var tp, var fp, var base}:
            var j = coord_to_index_list(coord)[0]
            var w = tp[coord][0]
            ap.store[1](
                Coord(base + j), ap[Coord(base + j)][0] + fp[coord][0] * w
            )
            wp.store[1](Coord(base + j), wp[Coord(base + j)][0] + w * w)

        elementwise[simd_width=1, target="gpu"](add, Coord(nperseg), ctx)
        ctx.synchronize()
        _ = frame^
    var out = Static[dtype, out_n]._uninitialized(ctx)
    var op = out.tile()

    @always_inline
    def finish[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var ap, var wp, var op}:
        var i = coord_to_index_list(coord)[0]
        var w = wp[Coord(i + trim)][0]
        var value = Scalar[dtype](0)
        if w > 0:
            value = ap[Coord(i + trim)][0] / w
        op.store[1](coord, value)

    elementwise[simd_width=1, target="gpu"](finish, Coord(out_n), ctx)
    ctx.synchronize()
    return out^


def istft[
    dtype: DType,
    keep: Int,
    frames: Int,
    nperseg: Int,
    noverlap: Int,
    gpu: Bool = False,
](
    mut spectra: STFT[dtype, keep, frames], window: StaticString = "hann"
) raises -> Static[
    dtype,
    nperseg + (frames - 1) * (nperseg - noverlap) - 2 * (nperseg // 2),
] where (
    dtype.is_floating_point()
    and nperseg > 1
    # `get_window`'s own clause, restated: the prover does no arithmetic on
    # evidence, so `nperseg > 1` does not discharge `nperseg > 0`.
    and nperseg > 0
    and noverlap >= 0
):
    """The inverse short-time Fourier transform, by windowed overlap-add.
    `scipy.signal.istft(Zxx, window=window, nperseg, noverlap,
    boundary=True)`.

    `stft`'s inverse, and the round trip recovers the signal: each column
    is scaled back by `sum(w)`, inverted with `irfft`, multiplied by the
    window again, accumulated at its hop position, and finally divided by
    the summed squared window at each sample -- the least-squares
    reconstruction, which is what makes the result exact wherever the
    window satisfies COLA rather than only approximate.

    The `nperseg // 2` boundary samples `stft` prepends and appends are cut
    off, so `istft(stft(x))` lines up with `x` from index zero. The result
    can still be *longer* than the original, because `stft` extends the
    signal to a whole number of hops and there is nothing in `Zxx` saying
    where the original ended; SciPy has the same property. Take the first
    `n` samples.

    `window` must be the one `stft` used -- the spectra do not record it.
    **Tier 2.**

    **`nperseg` and `noverlap` are explicit parameters**, so a round trip
    reads `istft[nperseg=8, noverlap=4](stft[nperseg=8](x))`. They are
    not defaulted from `keep`, and that is forced rather than chosen: the
    `keep` a caller receives is `stft`'s *unevaluated* `nperseg // 2 + 1`,
    and the `where` prover cannot fold `//` any more than it can fold `%`,
    so every clause derived from `keep` is undischargeable. `irfft` takes
    its `n` for the same reason. The agreement between the two is a
    `comptime assert` below.

    `ponytail:` `frames` separate `irfft` launches, one per column, where
    the forward direction transforms every frame as one batch on the lane
    engine. The upgrade is a batched inverse of the same shape
    `_framed` uses forward; at the frame counts a spectrogram has, the
    launches dominate above a few hundred frames.
    """
    # Asserted rather than constrained in the `where` clause: `keep` and
    # `frames` reach a caller as `stft`'s unevaluated `nperseg // 2 + 1`
    # and `_frame_count(...)`, and the prover folds neither a `//` nor a
    # `def` call (`findings.mdc`).
    comptime assert frames >= 1, "istft: frames must be at least 1"
    comptime assert (
        keep == nperseg // 2 + 1
    ), "istft: nperseg disagrees with the spectrum's bin count"
    comptime assert noverlap < nperseg, "noverlap must lie in [0, nperseg)"
    comptime step = nperseg - noverlap
    comptime padded = nperseg + (frames - 1) * step
    comptime trim = nperseg // 2
    comptime out_n = padded - 2 * trim

    var ctx = spectra.frequencies.context()
    var win = get_window[dtype=dtype, n=nperseg](window, ctx=ctx)
    var sums = _window_sums(win)
    var taps = win.to_host()

    comptime if gpu:
        if not spectra.frequencies.on_host():
            return _istft_device[keep, frames, nperseg, step, trim, out_n](
                spectra, win, sums[0], ctx
            )
    var re = spectra.real.to_host()
    var im = spectra.imag.to_host()

    var acc = List[Float64](length=padded, fill=0.0)
    var weight = List[Float64](length=padded, fill=0.0)
    var gain = sums[0]

    for f in range(frames):
        # Column `f` of the spectrum, with `stft`'s 1/sum(w) undone.
        var col_re = List[Scalar[dtype]](capacity=keep)
        var col_im = List[Scalar[dtype]](capacity=keep)
        for k in range(keep):
            col_re.append(re[k * frames + f] * Scalar[dtype](gain))
            col_im.append(im[k * frames + f] * Scalar[dtype](gain))
        var column: Spectrum[dtype, keep] = (
            Static[dtype, keep](col_re^, ctx),
            Static[dtype, keep](col_im^, ctx),
        )
        var frame = irfft[gpu=gpu, n=nperseg](column^).to_host()

        var base = f * step
        for j in range(nperseg):
            var w = Float64(taps[j])
            acc[base + j] += Float64(frame[j]) * w
            weight[base + j] += w * w

    var values = List[Scalar[dtype]](capacity=out_n)
    for i in range(out_n):
        var at = i + trim
        var w = weight[at]
        # A sample no window covered cannot be reconstructed; zero rather
        # than a division by zero, which is what SciPy's masked divide does.
        values.append(Scalar[dtype](acc[at] / w if w > 0.0 else 0.0))
    return Static[dtype, out_n](values^, ctx)


def hilbert[
    T: TensorLike,
    gpu: Bool = False,
](x: T) raises -> Spectrum[T.dtype, dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] > 0)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """The analytic signal of `x`: real part `x`, imaginary part its
    Hilbert transform. `scipy.signal.hilbert(x)`, as a real/imaginary pair.

    Transform, zero the negative frequencies and double the positive ones
    (DC and, for even `n`, Nyquist kept at one), transform back -- SciPy's
    construction, in one launch between two transforms. The envelope is the
    pair's magnitude and the instantaneous phase its angle, which is what
    the analytic signal is for.
    """
    comptime n = dim[T, 0]
    var ctx = x.context()
    var spectrum = fft[gpu=gpu](
        Spectrum[T.dtype, n](
            _same_order(x, Static[T.dtype, n]._static_layout()),
            zeros[T.dtype, n](ctx),
        )
    )
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var re = spectrum[0].tile().as_unsafe_any_origin()
    var im = spectrum[1].tile().as_unsafe_any_origin()

    @always_inline
    def weight[w: Int, alignment: Int = 1](coord: Coord) {var re, var im}:
        var k = coord_to_index_list(coord)[0]
        var h = Scalar[T.dtype](0)
        if k == 0 or (n % 2 == 0 and k == n // 2):
            h = Scalar[T.dtype](1)
        elif k < (n + 1) // 2:
            h = Scalar[T.dtype](2)
        re.store[1](Coord(k), re[Coord(k)] * h)
        im.store[1](Coord(k), im[Coord(k)] * h)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        weight, Coord(n), ctx
    )
    ctx.synchronize()
    return ifft[gpu=gpu](spectrum^)
