"""Discrete Fourier transforms over `numax.core.tensor.Tensor`.

**This module is tier 2.** The stage loop runs on the host and each stage is
a device kernel, so nothing here is launchable *inside* a kernel body the
way the `FloatLike` tier is. `numax.fft`'s `Array` tier is that tier, and it is the
one that differentiates; this one is `Plain`-only and exists for the sizes
an `Array` cannot hold. The two are cross-referenced rather than ranked:
call the `Array` tier for a 64-point transform inside a per-lane kernel,
call this one for a four-million-point spectrogram.

## The MAX gate

MAX ships **no forward transform at all**. Its only one is `nn.irfft`:
inverse, real, last-axis, and NVIDIA-only, a thin wrapper over the private
`_cufft` package, so there is nothing on Metal or AMD either. This module
is therefore an **extend** in the contract's sense -- the gap is filled in
MAX's own idiom, `gpu: Bool` selecting `target`, device-resident
throughout -- rather than a delegation.

## Complex over a dtype-monomorphic tensor

A `Tensor` owns a `DeviceBuffer[dtype]` and `DType` is MAX's closed enum of
machine scalars, so `Complex[T]` cannot live in one; that is the same
structural fact that keeps every `FloatLike` conformer out of this tier.
The transform therefore travels as **a pair of real tensors**, real and
imaginary, rather than as one interleaved tensor with a trailing axis of 2.
The pair is what `rfft` naturally produces, and it keeps every butterfly's
reads unit-stride where interleaving would make them stride-2 gathers.

## One engine, over lanes

Every transform here is `batch` independent transforms of length `n`,
lane `b` of a rank-2 view into lane `b` of another. A 1-D `fft` is that
engine at `batch = 1`; `fft2` is the engine along the rows and then, through
a zero-copy `TileTensor.transpose()` of the same buffer, along the columns,
so the row-column decomposition costs no transpose pass and no second set
of kernels. The rank-2 view is built over the tensor's own pointer with a
`row_major[rows, cols]()` layout -- the construction `numax.core.functional`'s
runtime `map` uses to flatten, run the other way -- so no `Tensor` is ever
reshaped or copied to get there.

The N-d transforms reuse the same trick one level up. `fftn` transforms
the current **last** axis and writes through the transpose of an
`n x batch` view of the destination, so the axis just done becomes the
first and the next one is last; after one pass per axis the order is back
where it started. The transpose rides on the transform's own stores, so
an N-d transform is exactly `rank` engine runs. `rfftn` and `irfftn` do
the same around the real-input half, writing the kept half bin-major so
the complex passes and the conjugate-symmetric mirror read it where it
lies.

## The algorithm, and the launch count

Cooley-Tukey, decimation in time, in three kinds of launch:

1. One **fused** launch does the bit-reversal gather and the first
   `min(log2(n), 6)` stages together, in registers. A thread owns the 64
   consecutive destination indices `[t*64, (t+1)*64)`, and after bit
   reversal every butterfly whose span is at most 64 has both of its
   indices inside that block, so those six stages never leave the thread.
2. Every remaining **pair** of stages is one **radix-4** launch of
   `batch * n/4` butterflies -- two radix-2 stages composed into one
   four-point butterfly on `i, i+h, i+2h, i+3h`.
3. An odd remaining stage ends with a plain radix-2 launch of
   `batch * n/2`.

So `1 + ceil((log2(n) - 6) / 2)` launches: **7** at `n = 2^17`, where one
stage per launch plus a permutation took 18, and **1** at every `n <= 64`.
The inverse `1/n` rides on the last launch's stores rather than costing a
pass of its own, and the data never touches the host in between -- the same
device-residency rule the blocked factorizations follow.

The stages run **in place** over `dst`, which is safe rather than lucky:
butterfly `t` of a stage touches exactly the pair `(i, i + half)` of its
own lane -- the quartet `(i, i+h, i+2h, i+3h)` for radix-4 -- and those are
disjoint across `t`, so no two threads of a launch address the same
element. The fused launch is the one exception and needs no argument: it
reads `src` and writes `dst`.

The fused block is what Stockham autosort would have been for: it removes
the standalone permutation pass, and it does it by keeping the gather where
the arithmetic already is rather than by carrying a second buffer. The
per-thread cost is `2 * 64` scalars in registers, which is what caps the
block at six stages.

Twiddles come from a table of `n/2` entries built once per transform,
`W[q] = exp(-2*pi*i*q/n)`, which every stage indexes with a stride: a stage
of span `s` reads `W[pos * (n/s)]`. Two reasons, and neither is the obvious
one. The table is evaluated on the host in `Float64` and rounded once into
`dtype`, so at `float32` it is *more* accurate than computing the angle in
the working precision inside the kernel. And Metal has no `float64`
transcendentals at all -- `air.sin.f64` and `air.cos.f64` are rejected
outright -- so a kernel that computes its own angles in `Float64` does not
compile for a device at any `dtype`. The inverse transform conjugates this
same table rather than building a second one.

`gpu=True` is `float32` on Apple silicon, which is Metal's limit rather than
this module's: Metal rejects `double` loads outright, so a `float64` tensor
does not compile for it in any kernel numax writes (`findings.mdc` records
the same rejection for the Bessel recurrences). CUDA has no such
restriction.

## Any length: Bluestein

The radix-2 engine needs a power of two. Every other length goes through
Bluestein's chirp-z identity, `jk = (j^2 + k^2 - (k-j)^2) / 2`, which turns
a length-`n` DFT into one circular convolution of length `m =
next_fast_len(2n - 1)` -- a power of two, so the radix-2 engine runs it:
pre-multiply by the chirp `exp(-i*pi*j^2/n)`, three length-`m` transforms
(the chirp's, the data's, and the inverse of their product), post-multiply
by the chirp again. `_dft` picks the path from `n` at compile time, so the
public transforms take any `n > 0` and a caller never names the algorithm.

The cost is honest and stated: a length-`n` Bluestein transform is three
radix-2 transforms of a length between `2n` and `4n`, plus three
`elementwise` passes, so it runs roughly six to twelve times slower than a
power-of-two transform of length `n` and its rounding error is that of the
length-`m` engine with two extra complex products -- about twice a
power-of-two transform's. `next_fast_len` exists so a caller who can pad
does. The chirp angles are formed from `j^2 mod 2n` on the host in
`Float64`, so they never lose digits to a large `j^2`.

The `Array` tier stays power-of-two: Bluestein triples the register
footprint, which is the one resource that tier is built around.
"""

from std.math import cos as _cos, sin as _sin, sqrt as _sqrt
from std.memory import stack_allocation
from std.sys.info import simd_width_of, size_of

from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import TensorLayout, row_major
from max.algorithm.functional import parallelize
from max.gpu import AddressSpace, barrier, block_dim, block_idx, thread_idx
from numax.core._drive import _can_auto_gpu, elementwise
from max.gpu.host import DeviceContext
from std.collections import Array

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import _DEVICE_FILL, Static, Tensor, zeros
from ..core.complex import Complex
from ..core.complex_tensor import StaticComplex
from ..core.numeric import FloatLike
from ._array.fft import fft as _array_fft
from ._array.fft import fft2 as _array_fft2
from ._array.fft import fftfreq as _array_fftfreq
from ._array.fft import fftshift as _array_fftshift
from ._array.fft import ifft as _array_ifft
from ._array.fft import ifft2 as _array_ifft2
from ._array.fft import ifftshift as _array_ifftshift
from ._array.fft import irfft as _array_irfft
from ._array.fft import rfft as _array_rfft
from ._array.fft import rfftfreq as _array_rfftfreq

comptime _TWO_PI = 6.283185307179586
comptime _PI = 3.141592653589793

comptime _FUSED_STAGES = 6
"""How many radix-2 stages the first launch runs in registers.

A thread owns `2^_FUSED_STAGES` consecutive destination indices of one
lane. After the bit-reversal gather, a stage whose span is at most that
block addresses only indices inside it, so the gather and those stages fuse
into a single launch. The price is `2 * 2^_FUSED_STAGES` scalars live per
thread -- 128 at six, which is what caps it: eight stages would be 512 and
spill on any device. Below that the block is `n` itself, so every
`n <= 64` transform is one launch in total.
"""

comptime Spectrum[dtype: DType, *dims: Int] = Tuple[
    Static[dtype, *dims], Static[dtype, *dims]
]
"""A complex array over `Tensor`, as `(real, imaginary)`.

One value rather than two arguments so the transforms compose --
`ifft(fft(x))` type-checks, where a pair of `mut` arguments read as aliasing
each other when they come out of the same tuple. `numax` still owns exactly
one tensor type; this is a pair of them, not a new one.

The shape is `Static`'s own: `Spectrum[dtype, n]` is the sequence `fft`
takes and `Spectrum[dtype, rows, cols]` the image `fft2` does.

Parameters:
    dtype: The floating-point element type of both halves.
    dims: The shape shared by the real and imaginary tensors.
"""

comptime _Lanes[dtype: DType, LayoutType: TensorLayout] = TileTensor[
    dtype, LayoutType, MutAnyOrigin
]
"""What the engine transforms along: a rank-2 view whose `[b, i]` is
element `i` of lane `b`.

Any rank-2 layout, so a row-major view walks a matrix's rows and its
`transpose()` walks the columns of the same memory, and the kernels never
know which."""


def _log2_exact(n: Int) -> Int:
    """`log2(n)` for a power-of-two `n`, at compile time. The stage count."""
    var bits = 0
    var rest = n
    while rest > 1:
        rest >>= 1
        bits += 1
    return bits


def _reverse_bits(value: Int, bits: Int) -> Int:
    """`value`'s low `bits` bits, reversed. The permutation the first pass
    applies."""
    var out = 0
    var rest = value
    for _ in range(bits):
        out = (out << 1) | (rest & 1)
        rest >>= 1
    return out


def _is_power_of_two(n: Int) -> Bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: Int) -> Int:
    """The smallest power of two `>= n`; `1` for `n <= 1`."""
    var m = 1
    while m < n:
        m <<= 1
    return m


def next_fast_len(n: Int) -> Int:
    """The smallest length `>= n` this module transforms at full speed --
    the next power of two. `scipy.fft.next_fast_len`, for numax's engine.

    SciPy's answer is the next 2-3-5-7-11-smooth number because pocketfft
    has a radix for each of those primes; this engine has radix 2 and
    Bluestein, so its fast lengths are the powers of two and every other
    length costs three transforms of `next_fast_len(2n - 1)`. Same contract
    -- "pad to this and the transform is cheapest" -- and a different set,
    which is why the name is kept and the divergence is recorded in
    `docs/parity.md`. Zero-padding changes the frequency grid (`fftfreq`)
    but not what the spectrum says about the signal.

    Usable at compile time: `comptime m = next_fast_len(1000)` is `1024`.

    Args:
        n: The minimum length the caller needs.

    Returns:
        The smallest power of two `>= n`, or `1` for `n <= 1`.
    """
    return _next_power_of_two(n)


def _as_matrix[
    T: TensorLike,
    rows: Int,
    cols: Int,
](t: T) -> _Lanes[T.dtype, type_of(row_major[rows, cols]())]:
    """`t`'s storage seen as a `rows x cols` row-major matrix, with no copy.

    The tensor's elements are contiguous and row-major, so a rank-2 layout
    over the same pointer addresses the same memory in the same order --
    the construction the runtime `map` in `numax.core.functional` uses to
    flatten, run the other way. `rows * cols` must equal `t`'s element
    count; every caller here passes `t`'s own shape or `(1, n)`.

    Valid only while `t` is alive, like `tile()`; the origin is erased.
    """
    var v: _Lanes[T.dtype, type_of(row_major[rows, cols]())] = TileTensor(
        t.tile()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin](),
        row_major[rows, cols](),
    )
    return v


def _build_twiddles_octant[
    dtype: DType, n: Int
]() -> Tuple[List[Scalar[dtype]], List[Scalar[dtype]]]:
    """Build `W[q] = exp(-2*pi*i*q/n)` for `q in 0..n/2` using exact octant
    symmetry (4x fewer `cos`/`sin` evaluations than a linear scan)."""
    comptime half_n = n // 2
    comptime table = half_n if half_n > 0 else 1
    var tw_re = List[Scalar[dtype]](length=table, fill=Scalar[dtype](0))
    var tw_im = List[Scalar[dtype]](length=table, fill=Scalar[dtype](0))
    tw_re[0] = Scalar[dtype](1)
    tw_im[0] = Scalar[dtype](0)
    comptime if n >= 8:
        comptime qtr = n // 4
        comptime oct = n // 8
        tw_re[qtr] = Scalar[dtype](0)
        tw_im[qtr] = Scalar[dtype](-1)
        for q in range(1, oct + 1):
            var angle = -_TWO_PI * Float64(q) / Float64(n)
            var c = Scalar[dtype](_cos(angle))
            var s = Scalar[dtype](_sin(angle))
            tw_re[q] = c
            tw_im[q] = s
            tw_re[qtr - q] = -s
            tw_im[qtr - q] = -c
            tw_re[qtr + q] = s
            tw_im[qtr + q] = -c
            tw_re[half_n - q] = -c
            tw_im[half_n - q] = s
    elif n >= 4:
        tw_re[1] = Scalar[dtype](0)
        tw_im[1] = Scalar[dtype](-1)
    return (tw_re^, tw_im^)


def _fft_shared_gpu[
    dtype: DType,
    n: Int,
    bits: Int,
    inverse: Bool,
    SrcLayout: TensorLayout,
    DstLayout: TensorLayout,
](
    src_re: _Lanes[dtype, SrcLayout],
    src_im: _Lanes[dtype, SrcLayout],
    dst_re: _Lanes[dtype, DstLayout],
    dst_im: _Lanes[dtype, DstLayout],
):
    """Single-CTA shared-memory FFT for one lane per block (`2 * n * sizeof <= 32 KB`).

    Eliminates intermediate global-memory stage launches and host-to-device
    twiddle transfers: every butterfly stage executes in on-chip shared memory.
    """
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var s_re = stack_allocation[
        n, Scalar[dtype], address_space=AddressSpace.shared
    ]()
    var s_im = stack_allocation[
        n, Scalar[dtype], address_space=AddressSpace.shared
    ]()

    # Cooperative bit-reversed load from global memory into shared memory.
    var i = tid
    while i < n:
        var j = _reverse_bits(i, bits)
        s_re[unsafe_offset=i] = src_re[Coord(b, j)]
        s_im[unsafe_offset=i] = src_im[Coord(b, j)]
        i += bdim
    barrier()

    # All `bits` butterfly stages in shared memory.
    comptime sign = Float64(1.0) if inverse else Float64(-1.0)
    comptime for stage in range(bits):
        comptime half = 1 << stage
        comptime span = half << 1
        comptime dtheta = Scalar[dtype](sign * _TWO_PI / Float64(span))
        var t = tid
        while t < (n >> 1):
            var pos = t & (half - 1)
            var idx0 = ((t >> stage) << (stage + 1)) + pos
            var idx1 = idx0 + half
            var wr = Scalar[dtype](1)
            var wi = Scalar[dtype](0)
            comptime if half > 1:
                comptime if dtype == DType.float32:
                    var a32 = Float32(dtheta) * Float32(pos)
                    wr = Scalar[dtype](_cos(a32))
                    wi = Scalar[dtype](_sin(a32))
                else:
                    var a64 = Float64(dtheta) * Float64(pos)
                    wr = Scalar[dtype](_cos(a64))
                    wi = Scalar[dtype](_sin(a64))
            var ur = s_re[unsafe_offset=idx0]
            var ui = s_im[unsafe_offset=idx0]
            var vr = s_re[unsafe_offset=idx1]
            var vi = s_im[unsafe_offset=idx1]
            var tr = vr * wr - vi * wi
            var ti = vr * wi + vi * wr
            s_re[unsafe_offset=idx0] = ur + tr
            s_im[unsafe_offset=idx0] = ui + ti
            s_re[unsafe_offset=idx1] = ur - tr
            s_im[unsafe_offset=idx1] = ui - ti
            t += bdim
        barrier()

    # Cooperative store back to global memory (fusing `1/n` on inverse).
    comptime inv_scale = Scalar[dtype](1.0 / Float64(n))
    i = tid
    while i < n:
        comptime if inverse:
            dst_re.store[1](Coord(b, i), s_re[unsafe_offset=i] * inv_scale)
            dst_im.store[1](Coord(b, i), s_im[unsafe_offset=i] * inv_scale)
        else:
            dst_re.store[1](Coord(b, i), s_re[unsafe_offset=i])
            dst_im.store[1](Coord(b, i), s_im[unsafe_offset=i])
        i += bdim


def _radix2_cpu_lane[
    dtype: DType,
    n: Int,
    bits: Int,
    inverse: Bool,
    SrcLayout: TensorLayout,
](
    src_re: _Lanes[dtype, SrcLayout],
    src_im: _Lanes[dtype, SrcLayout],
    b: Int,
    out_re: Pointer[Scalar[dtype], MutAnyOrigin],
    out_im: Pointer[Scalar[dtype], MutAnyOrigin],
    tw_re: Pointer[Scalar[dtype], MutAnyOrigin],
    tw_im: Pointer[Scalar[dtype], MutAnyOrigin],
):
    """SIMD-vectorized Stockham/Cooley-Tukey radix-4 + radix-2 FFT for one
    contiguous CPU lane `b`, operating directly on `out_re`/`out_im`."""
    comptime fused = bits if bits < _FUSED_STAGES else _FUSED_STAGES
    comptime blk = 1 << fused
    comptime blocks = n // blk
    comptime rest = bits - fused
    comptime pairs = rest // 2
    comptime tail = rest % 2
    comptime scale = Scalar[dtype](1.0 / Float64(n))
    comptime W = simd_width_of[dtype]()

    # Phase 1: Fused bit-reversal gather + first `fused` stages in registers.
    for t in range(blocks):
        var high = _reverse_bits(t, bits - fused)
        var ar = Array[Scalar[dtype], blk](uninitialized=True)
        var ai = Array[Scalar[dtype], blk](uninitialized=True)
        comptime for l in range(blk):
            comptime low = _reverse_bits(l, fused)
            var j = low * blocks + high
            ar[l] = src_re[Coord(b, j)]
            ai[l] = src_im[Coord(b, j)]

        comptime for stage in range(fused):
            comptime half = 1 << stage
            comptime span = half << 1
            comptime stride = n // span
            comptime for pos in range(half):
                comptime q = pos * stride
                var wr = tw_re[unsafe_offset=q]
                var wi = tw_im[unsafe_offset=q]
                comptime if inverse:
                    wi = -wi
                comptime for group in range(blk // span):
                    comptime i = group * span + pos
                    comptime j = i + half
                    var vr = ar[j]
                    var vi = ai[j]
                    var tr = vr * wr - vi * wi
                    var ti = vr * wi + vi * wr
                    var ur = ar[i]
                    var ui = ai[i]
                    ar[i] = ur + tr
                    ai[i] = ui + ti
                    ar[j] = ur - tr
                    ai[j] = ui - ti

        var dst_off = t * blk
        comptime for l in range(blk):
            comptime if inverse and rest == 0:
                out_re[unsafe_offset=dst_off + l] = ar[l] * scale
                out_im[unsafe_offset=dst_off + l] = ai[l] * scale
            else:
                out_re[unsafe_offset=dst_off + l] = ar[l]
                out_im[unsafe_offset=dst_off + l] = ai[l]

    # Phase 2: SIMD-vectorized radix-4 stages (`h >= 64`, always divisible by W).
    comptime for p in range(pairs):
        comptime s = fused + 2 * p
        comptime h = 1 << s
        comptime quad = h << 2
        comptime stride4 = n // quad
        comptime groups = n // quad
        comptime scale_here = inverse and tail == 0 and p == pairs - 1
        comptime vw = W if h >= W else 1

        # Pre-stride twiddles for this stage into contiguous L1 arrays.
        var s_br = List[Scalar[dtype]](capacity=h)
        var s_bi = List[Scalar[dtype]](capacity=h)
        var s_ar = List[Scalar[dtype]](capacity=h)
        var s_ai = List[Scalar[dtype]](capacity=h)
        for pos in range(h):
            var qb = pos * stride4
            var br = tw_re[unsafe_offset=qb]
            var bi = tw_im[unsafe_offset=qb]
            var arw = tw_re[unsafe_offset=qb + qb]
            var aiw = tw_im[unsafe_offset=qb + qb]
            comptime if inverse:
                bi = -bi
                aiw = -aiw
            s_br.append(br)
            s_bi.append(bi)
            s_ar.append(arw)
            s_ai.append(aiw)
        var p_br = s_br.unsafe_ptr()
        var p_bi = s_bi.unsafe_ptr()
        var p_ar = s_ar.unsafe_ptr()
        var p_ai = s_ai.unsafe_ptr()

        for g in range(groups):
            var base0 = g * quad
            var base1 = base0 + h
            var base2 = base1 + h
            var base3 = base2 + h
            var pos = 0
            while pos < h:
                var br = p_br.unsafe_load[width=vw](pos)
                var bi = p_bi.unsafe_load[width=vw](pos)
                var arw = p_ar.unsafe_load[width=vw](pos)
                var aiw = p_ai.unsafe_load[width=vw](pos)

                var a0r = out_re.unsafe_load[width=vw](base0 + pos)
                var a0i = out_im.unsafe_load[width=vw](base0 + pos)
                var a1r = out_re.unsafe_load[width=vw](base1 + pos)
                var a1i = out_im.unsafe_load[width=vw](base1 + pos)
                var a2r = out_re.unsafe_load[width=vw](base2 + pos)
                var a2i = out_im.unsafe_load[width=vw](base2 + pos)
                var a3r = out_re.unsafe_load[width=vw](base3 + pos)
                var a3i = out_im.unsafe_load[width=vw](base3 + pos)

                var z1r = a1r * arw - a1i * aiw
                var z1i = a1r * aiw + a1i * arw
                var z3r = a3r * arw - a3i * aiw
                var z3i = a3r * aiw + a3i * arw

                var b0r = a0r + z1r
                var b0i = a0i + z1i
                var b1r = a0r - z1r
                var b1i = a0i - z1i
                var b2r = a2r + z3r
                var b2i = a2i + z3i
                var b3r = a2r - z3r
                var b3i = a2i - z3i

                var c2r = b2r * br - b2i * bi
                var c2i = b2r * bi + b2i * br
                var e3r = b3r * br - b3i * bi
                var e3i = b3r * bi + b3i * br
                comptime if inverse:
                    var swap = e3r
                    e3r = -e3i
                    e3i = swap
                else:
                    var swap = e3r
                    e3r = e3i
                    e3i = -swap

                comptime if scale_here:
                    var k = SIMD[dtype, vw](scale)
                    out_re.unsafe_store[width=vw](base0 + pos, (b0r + c2r) * k)
                    out_im.unsafe_store[width=vw](base0 + pos, (b0i + c2i) * k)
                    out_re.unsafe_store[width=vw](base1 + pos, (b1r + e3r) * k)
                    out_im.unsafe_store[width=vw](base1 + pos, (b1i + e3i) * k)
                    out_re.unsafe_store[width=vw](base2 + pos, (b0r - c2r) * k)
                    out_im.unsafe_store[width=vw](base2 + pos, (b0i - c2i) * k)
                    out_re.unsafe_store[width=vw](base3 + pos, (b1r - e3r) * k)
                    out_im.unsafe_store[width=vw](base3 + pos, (b1i - e3i) * k)
                else:
                    out_re.unsafe_store[width=vw](base0 + pos, b0r + c2r)
                    out_im.unsafe_store[width=vw](base0 + pos, b0i + c2i)
                    out_re.unsafe_store[width=vw](base1 + pos, b1r + e3r)
                    out_im.unsafe_store[width=vw](base1 + pos, b1i + e3i)
                    out_re.unsafe_store[width=vw](base2 + pos, b0r - c2r)
                    out_im.unsafe_store[width=vw](base2 + pos, b0i - c2i)
                    out_re.unsafe_store[width=vw](base3 + pos, b1r - e3r)
                    out_im.unsafe_store[width=vw](base3 + pos, b1i - e3i)
                pos += vw
        _ = s_br^
        _ = s_bi^
        _ = s_ar^
        _ = s_ai^

    # Phase 3: Optional trailing SIMD radix-2 stage (`stride == 1`, twiddles unit-stride).
    comptime if tail == 1:
        comptime half = 1 << (bits - 1)
        comptime vw = W if half >= W else 1
        var pos = 0
        while pos < half:
            var wr = tw_re.unsafe_load[width=vw](pos)
            var wi = tw_im.unsafe_load[width=vw](pos)
            comptime if inverse:
                wi = -wi
            var ur = out_re.unsafe_load[width=vw](pos)
            var ui = out_im.unsafe_load[width=vw](pos)
            var vr = out_re.unsafe_load[width=vw](pos + half)
            var vi = out_im.unsafe_load[width=vw](pos + half)
            var tr = vr * wr - vi * wi
            var ti = vr * wi + vi * wr
            comptime if inverse:
                var k = SIMD[dtype, vw](scale)
                out_re.unsafe_store[width=vw](pos, (ur + tr) * k)
                out_im.unsafe_store[width=vw](pos, (ui + ti) * k)
                out_re.unsafe_store[width=vw](pos + half, (ur - tr) * k)
                out_im.unsafe_store[width=vw](pos + half, (ui - ti) * k)
            else:
                out_re.unsafe_store[width=vw](pos, ur + tr)
                out_im.unsafe_store[width=vw](pos, ui + ti)
                out_re.unsafe_store[width=vw](pos + half, ur - tr)
                out_im.unsafe_store[width=vw](pos + half, ui - ti)
            pos += vw


def _radix2[
    dtype: DType,
    batch: Int,
    n: Int,
    gpu: Bool,
    inverse: Bool,
    SrcLayout: TensorLayout,
    DstLayout: TensorLayout,
](
    src_re: _Lanes[dtype, SrcLayout],
    src_im: _Lanes[dtype, SrcLayout],
    dst_re: _Lanes[dtype, DstLayout],
    dst_im: _Lanes[dtype, DstLayout],
    ctx: DeviceContext,
) raises:
    """The engine: `batch` transforms of length `n`, lane `b` of `src` into
    lane `b` of `dst`.

    On CPU: SIMD-vectorized radix-4/radix-2 engine with octant-symmetric
    twiddles and L1-resident contiguous lane execution.
    On GPU: single-CTA shared-memory FFT for `2 * n * sizeof(dtype) <= 32 KB`
    (`n <= 4096` at `float32`, `n <= 2048` at `float64`), falling back to the
    fused register block + radix-4/radix-2 multi-launch engine for larger `n`.
    """
    comptime bits = _log2_exact(n)
    comptime half_n = n // 2
    comptime table = half_n if half_n > 0 else 1

    # Fast path 1: GPU single-CTA shared-memory FFT (1 launch, zero H2D twiddles).
    comptime if gpu and n >= 2 and (2 * n * size_of[Scalar[dtype]]()) <= 32768:
        comptime bdim = 256 if half_n >= 256 else (half_n if half_n >= 1 else 1)
        rebind_var[DeviceContext[]](ctx).enqueue_function[
            _fft_shared_gpu[
                dtype,
                n,
                bits,
                inverse,
                SrcLayout,
                DstLayout,
            ]
        ](
            src_re,
            src_im,
            dst_re,
            dst_im,
            grid_dim=batch,
            block_dim=bdim,
        )
        ctx.synchronize()
        return

    # Fast path 2: CPU SIMD-vectorized direct host-pointer engine.
    comptime if not gpu:
        var tw = _build_twiddles_octant[dtype, n]()
        var tw_re_ptr = tw[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var tw_im_ptr = tw[1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dst_s0 = Int(dst_re.layout.stride[0]().value())
        var dst_s1 = Int(dst_re.layout.stride[1]().value())
        var dst_re_base = dst_re.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dst_im_base = dst_im.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        @always_inline
        def run_lane(
            b: Int,
        ) {
            var src_re,
            var src_im,
            var dst_re,
            var dst_im,
            var dst_re_base,
            var dst_im_base,
            var dst_s0,
            var dst_s1,
            var tw_re_ptr,
            var tw_im_ptr,
        }:
            if dst_s1 == 1:
                _radix2_cpu_lane[dtype, n, bits, inverse, SrcLayout](
                    src_re,
                    src_im,
                    b,
                    dst_re_base.unsafe_offset(b * dst_s0),
                    dst_im_base.unsafe_offset(b * dst_s0),
                    tw_re_ptr,
                    tw_im_ptr,
                )
            else:
                var tmp_re = List[Scalar[dtype]](
                    length=n, fill=Scalar[dtype](0)
                )
                var tmp_im = List[Scalar[dtype]](
                    length=n, fill=Scalar[dtype](0)
                )
                _radix2_cpu_lane[dtype, n, bits, inverse, SrcLayout](
                    src_re,
                    src_im,
                    b,
                    tmp_re.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                    tmp_im.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                    tw_re_ptr,
                    tw_im_ptr,
                )
                for i in range(n):
                    dst_re.store[1](Coord(b, i), tmp_re[i])
                    dst_im.store[1](Coord(b, i), tmp_im[i])

        comptime if batch > 1 and (batch * n) >= 16384:
            parallelize(run_lane, batch)
        else:
            for b in range(batch):
                run_lane(b)
        _ = tw^
        return

    # Large-N GPU path (n > 4096 at float32 / n > 2048 at float64):
    # fused 6-stage block + radix-4 launches + optional radix-2 tail.
    comptime fused = bits if bits < _FUSED_STAGES else _FUSED_STAGES
    comptime blk = 1 << fused
    comptime blocks = n // blk
    comptime rest = bits - fused
    comptime pairs = rest // 2
    comptime tail = rest % 2

    comptime scale = 1.0 / Float64(n)

    var tw_re, tw_im = _build_twiddles_octant[dtype, n]()
    var wr_all = Static[dtype, table](tw_re^, ctx)
    var wi_all = Static[dtype, table](tw_im^, ctx)

    var sre = src_re
    var sim = src_im
    var dre = dst_re
    var dim = dst_im
    var fwr = wr_all.tile()
    var fwi = wi_all.tile()

    @always_inline
    def fused_block[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var sre, var sim, var dre, var dim, var fwr, var fwi}:
        var idx = coord_to_index_list(coord)
        var b = idx[0]
        var t = idx[1]
        # `rev(t * blk + l, bits)` splits, because `l` is exactly the low
        # `fused` bits: `rev_fused(l) * blocks + rev(t, bits - fused)`. One
        # reversal per thread rather than one per element.
        var high = _reverse_bits(t, bits - fused)
        var ar = Array[Scalar[dtype], blk](uninitialized=True)
        var ai = Array[Scalar[dtype], blk](uninitialized=True)
        comptime for l in range(blk):
            comptime low = _reverse_bits(l, fused)
            var j = low * blocks + high
            ar[l] = sre[Coord(b, j)]
            ai[l] = sim[Coord(b, j)]

        comptime for stage in range(fused):
            comptime half = 1 << stage
            comptime span = half << 1
            comptime stride = n // span
            # `pos` outermost so a twiddle is loaded once per stage per
            # position rather than once per butterfly.
            comptime for pos in range(half):
                comptime q = pos * stride
                var wr = fwr[Coord(q)]
                var wi = fwi[Coord(q)]
                comptime if inverse:
                    wi = -wi
                comptime for group in range(blk // span):
                    comptime i = group * span + pos
                    comptime j = i + half
                    var vr = ar[j]
                    var vi = ai[j]
                    var tr = vr * wr - vi * wi
                    var ti = vr * wi + vi * wr
                    var ur = ar[i]
                    var ui = ai[i]
                    ar[i] = ur + tr
                    ai[i] = ui + ti
                    ar[j] = ur - tr
                    ai[j] = ui - ti

        comptime for l in range(blk):
            var o = Coord(b, t * blk + l)
            comptime if inverse and rest == 0:
                dre.store[1](o, ar[l] * Scalar[dtype](scale))
                dim.store[1](o, ai[l] * Scalar[dtype](scale))
            else:
                dre.store[1](o, ar[l])
                dim.store[1](o, ai[l])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        fused_block, Coord(batch, blocks), ctx
    )

    # Two stages per launch: the quartet `(i, i+h, i+2h, i+3h)` is what a
    # span-`2h` stage composed with a span-`4h` one touches. `W^(n/4)` is
    # `-i` exactly, so the second pair's twiddle is a swap and a negation
    # rather than a third table read.
    comptime for p in range(pairs):
        comptime s = fused + 2 * p
        comptime h = 1 << s
        comptime quad = h << 2
        comptime stride4 = n // quad
        comptime scale_here = inverse and tail == 0 and p == pairs - 1
        var qre = dst_re
        var qim = dst_im
        var qwr = wr_all.tile()
        var qwi = wi_all.tile()

        @always_inline
        def radix4[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var qre, var qim, var qwr, var qwi}:
            var idx = coord_to_index_list(coord)
            var b = idx[0]
            var t = idx[1]
            var pos = t % h
            var i0 = (t // h) * quad + pos
            var i1 = i0 + h
            var i2 = i1 + h
            var i3 = i2 + h

            var qb = pos * stride4
            var br = qwr[Coord(qb)]
            var bi = qwi[Coord(qb)]
            var arw = qwr[Coord(qb + qb)]
            var aiw = qwi[Coord(qb + qb)]
            comptime if inverse:
                bi = -bi
                aiw = -aiw

            var a0r = qre[Coord(b, i0)]
            var a0i = qim[Coord(b, i0)]
            var a1r = qre[Coord(b, i1)]
            var a1i = qim[Coord(b, i1)]
            var a2r = qre[Coord(b, i2)]
            var a2i = qim[Coord(b, i2)]
            var a3r = qre[Coord(b, i3)]
            var a3i = qim[Coord(b, i3)]

            var z1r = a1r * arw - a1i * aiw
            var z1i = a1r * aiw + a1i * arw
            var z3r = a3r * arw - a3i * aiw
            var z3i = a3r * aiw + a3i * arw

            var b0r = a0r + z1r
            var b0i = a0i + z1i
            var b1r = a0r - z1r
            var b1i = a0i - z1i
            var b2r = a2r + z3r
            var b2i = a2i + z3i
            var b3r = a2r - z3r
            var b3i = a2i - z3i

            var c2r = b2r * br - b2i * bi
            var c2i = b2r * bi + b2i * br
            var e3r = b3r * br - b3i * bi
            var e3i = b3r * bi + b3i * br
            # Times `W^(n/4)`: `-i` forward, `+i` inverse.
            comptime if inverse:
                var swap = e3r
                e3r = -e3i
                e3i = swap
            else:
                var swap = e3r
                e3r = e3i
                e3i = -swap

            comptime if scale_here:
                comptime k = Scalar[dtype](scale)
                qre.store[1](Coord(b, i0), (b0r + c2r) * k)
                qim.store[1](Coord(b, i0), (b0i + c2i) * k)
                qre.store[1](Coord(b, i1), (b1r + e3r) * k)
                qim.store[1](Coord(b, i1), (b1i + e3i) * k)
                qre.store[1](Coord(b, i2), (b0r - c2r) * k)
                qim.store[1](Coord(b, i2), (b0i - c2i) * k)
                qre.store[1](Coord(b, i3), (b1r - e3r) * k)
                qim.store[1](Coord(b, i3), (b1i - e3i) * k)
            else:
                qre.store[1](Coord(b, i0), b0r + c2r)
                qim.store[1](Coord(b, i0), b0i + c2i)
                qre.store[1](Coord(b, i1), b1r + e3r)
                qim.store[1](Coord(b, i1), b1i + e3i)
                qre.store[1](Coord(b, i2), b0r - c2r)
                qim.store[1](Coord(b, i2), b0i - c2i)
                qre.store[1](Coord(b, i3), b1r - e3r)
                qim.store[1](Coord(b, i3), b1i - e3i)

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            radix4, Coord(batch, n // 4), ctx
        )

    # An odd remaining stage count leaves the widest stage on its own.
    comptime if tail == 1:
        comptime half = 1 << (bits - 1)
        comptime span = half << 1
        comptime stride = n // span
        var bre = dst_re
        var bim = dst_im
        var twr = wr_all.tile()
        var twi = wi_all.tile()

        @always_inline
        def butterfly[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var bre, var bim, var twr, var twi}:
            var idx = coord_to_index_list(coord)
            var b = idx[0]
            var t = idx[1]
            var pos = t % half
            var i = (t // half) * span + pos
            var j = i + half

            var q = pos * stride
            var wr = twr[Coord(q)]
            var wi = twi[Coord(q)]
            comptime if inverse:
                wi = -wi

            var ur = bre[Coord(b, i)]
            var ui = bim[Coord(b, i)]
            var vr = bre[Coord(b, j)]
            var vi = bim[Coord(b, j)]
            var tr = vr * wr - vi * wi
            var ti = vr * wi + vi * wr

            comptime if inverse:
                comptime k = Scalar[dtype](scale)
                bre.store[1](Coord(b, i), (ur + tr) * k)
                bim.store[1](Coord(b, i), (ui + ti) * k)
                bre.store[1](Coord(b, j), (ur - tr) * k)
                bim.store[1](Coord(b, j), (ui - ti) * k)
            else:
                bre.store[1](Coord(b, i), ur + tr)
                bim.store[1](Coord(b, i), ui + ti)
                bre.store[1](Coord(b, j), ur - tr)
                bim.store[1](Coord(b, j), ui - ti)

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            butterfly, Coord(batch, half_n), ctx
        )

    ctx.synchronize()

    # `tile()` erases the origin, so the twiddle tables are not kept alive
    # by the views the launches read through.
    _ = wr_all^
    _ = wi_all^


def _bluestein[
    dtype: DType,
    batch: Int,
    n: Int,
    gpu: Bool,
    inverse: Bool,
    SrcLayout: TensorLayout,
    DstLayout: TensorLayout,
](
    src_re: _Lanes[dtype, SrcLayout],
    src_im: _Lanes[dtype, SrcLayout],
    dst_re: _Lanes[dtype, DstLayout],
    dst_im: _Lanes[dtype, DstLayout],
    ctx: DeviceContext,
) raises:
    """Bluestein's chirp-z: `batch` length-`n` DFTs at any `n`, each as one
    circular convolution of length `m = next_fast_len(2n - 1)` run by
    `_radix2`. Same lanes contract as `_radix2`, any `n > 0`.

    With `w[j] = exp(s*i*pi*j^2/n)` (`s = -1` forward, `+1` inverse),
    `X[k] = w[k] * sum_j (x[j] w[j]) conj(w[k-j])`. The sum is a linear
    convolution over `k - j` in `(-n, n)`, which a circular one of length
    `m >= 2n - 1` reproduces exactly once `conj(w)` is wrapped -- `h[j] =
    h[m-j] = conj(w[j])` -- so no term aliases onto another. The
    convolution itself is `ifft(fft(a) * fft(h))` through the radix-2
    engine, whose own `1/m` is the convolution's normalization; the DFT's
    `1/n` for the inverse direction is applied in the last pass.

    Three `elementwise` passes (spread, multiply, collect) around three
    length-`m` transforms. `h`'s transform is recomputed per call rather
    than cached; at `O(m log m)` against the data's own transforms it is a
    fixed third of the work, and a cache would be the module's first piece
    of mutable global state.
    """
    comptime m = _next_power_of_two(2 * n - 1)
    comptime sign = 1.0 if inverse else -1.0

    # The chirp, with `j^2` reduced mod `2n` first: `exp(i*pi*j^2/n)` has
    # that period in `j^2`, and the reduced angle keeps every digit where
    # `j^2` itself would not past a few thousand.
    var wr = List[Scalar[dtype]](capacity=n)
    var wi = List[Scalar[dtype]](capacity=n)
    var hr = List[Scalar[dtype]](length=m, fill=Scalar[dtype](0))
    var hi = List[Scalar[dtype]](length=m, fill=Scalar[dtype](0))
    for j in range(n):
        var angle = sign * _PI * Float64((j * j) % (2 * n)) / Float64(n)
        var c = Scalar[dtype](_cos(angle))
        var d = Scalar[dtype](_sin(angle))
        wr.append(c)
        wi.append(d)
        # `h = conj(w)`, wrapped so `h[-j]` sits at `m - j`.
        hr[j] = c
        hi[j] = -d
        if j > 0:
            hr[m - j] = c
            hi[m - j] = -d
    var chirp_re = Static[dtype, n](wr^, ctx)
    var chirp_im = Static[dtype, n](wi^, ctx)
    var h_re = Static[dtype, m](hr^, ctx)
    var h_im = Static[dtype, m](hi^, ctx)

    # `H = fft(h)`, once per call.
    var big_h_re = Static[dtype, m]._uninitialized(ctx)
    var big_h_im = Static[dtype, m]._uninitialized(ctx)
    _radix2[dtype=dtype, batch=1, n=m, gpu=gpu, inverse=False](
        _as_matrix[rows=1, cols=m](h_re),
        _as_matrix[rows=1, cols=m](h_im),
        _as_matrix[rows=1, cols=m](big_h_re),
        _as_matrix[rows=1, cols=m](big_h_im),
        ctx,
    )

    # `a[b, j] = x[b, j] * w[j]` for `j < n`, zero to `m`.
    var a_re = Static[dtype, batch, m]._uninitialized(ctx)
    var a_im = Static[dtype, batch, m]._uninitialized(ctx)
    var sre = src_re
    var sim = src_im
    var are = a_re.tile()
    var aim = a_im.tile()
    var cre = chirp_re.tile()
    var cim = chirp_im.tile()

    @always_inline
    def spread[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var sre, var sim, var are, var aim, var cre, var cim}:
        var idx = coord_to_index_list(coord)
        var b = idx[0]
        var j = idx[1]
        if j < n:
            var xr = sre[Coord(b, j)]
            var xi = sim[Coord(b, j)]
            var wr = cre[Coord(j)]
            var wi = cim[Coord(j)]
            are.store[1](Coord(b, j), xr * wr - xi * wi)
            aim.store[1](Coord(b, j), xr * wi + xi * wr)
        else:
            are.store[1](Coord(b, j), Scalar[dtype](0))
            aim.store[1](Coord(b, j), Scalar[dtype](0))

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        spread, Coord(batch, m), ctx
    )

    # `A = fft(a)`, then `A *= H` in place, then `a = ifft(A)` back into
    # `a`'s buffers, which are free once `A` exists.
    var big_re = Static[dtype, batch, m]._uninitialized(ctx)
    var big_im = Static[dtype, batch, m]._uninitialized(ctx)
    _radix2[dtype=dtype, batch=batch, n=m, gpu=gpu, inverse=False](
        _as_matrix[rows=batch, cols=m](a_re),
        _as_matrix[rows=batch, cols=m](a_im),
        _as_matrix[rows=batch, cols=m](big_re),
        _as_matrix[rows=batch, cols=m](big_im),
        ctx,
    )
    var bre = big_re.tile()
    var bim = big_im.tile()
    var hre = big_h_re.tile()
    var him = big_h_im.tile()

    @always_inline
    def multiply[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var bre, var bim, var hre, var him}:
        var idx = coord_to_index_list(coord)
        var c = Coord(idx[0], idx[1])
        var ar = bre[c]
        var ai = bim[c]
        var gr = hre[Coord(idx[1])]
        var gi = him[Coord(idx[1])]
        bre.store[1](c, ar * gr - ai * gi)
        bim.store[1](c, ar * gi + ai * gr)

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        multiply, Coord(batch, m), ctx
    )
    _radix2[dtype=dtype, batch=batch, n=m, gpu=gpu, inverse=True](
        _as_matrix[rows=batch, cols=m](big_re),
        _as_matrix[rows=batch, cols=m](big_im),
        _as_matrix[rows=batch, cols=m](a_re),
        _as_matrix[rows=batch, cols=m](a_im),
        ctx,
    )

    # `X[k] = a[k] * w[k]`, and the inverse direction's `1/n`.
    comptime scale = 1.0 / Float64(n) if inverse else 1.0
    var dre = dst_re
    var dim = dst_im

    @always_inline
    def collect[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var are, var aim, var cre, var cim, var dre, var dim}:
        var idx = coord_to_index_list(coord)
        var b = idx[0]
        var k = idx[1]
        var ar = are[Coord(b, k)]
        var ai = aim[Coord(b, k)]
        var wr = cre[Coord(k)]
        var wi = cim[Coord(k)]
        dre.store[1](Coord(b, k), (ar * wr - ai * wi) * Scalar[dtype](scale))
        dim.store[1](Coord(b, k), (ar * wi + ai * wr) * Scalar[dtype](scale))

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        collect, Coord(batch, n), ctx
    )
    ctx.synchronize()

    # Every table and workspace was read through an origin-erased view.
    _ = chirp_re^
    _ = chirp_im^
    _ = h_re^
    _ = h_im^
    _ = big_h_re^
    _ = big_h_im^
    _ = a_re^
    _ = a_im^
    _ = big_re^
    _ = big_im^


def _dft[
    dtype: DType,
    batch: Int,
    n: Int,
    gpu: Bool,
    inverse: Bool,
    SrcLayout: TensorLayout,
    DstLayout: TensorLayout,
](
    src_re: _Lanes[dtype, SrcLayout],
    src_im: _Lanes[dtype, SrcLayout],
    dst_re: _Lanes[dtype, DstLayout],
    dst_im: _Lanes[dtype, DstLayout],
    ctx: DeviceContext,
) raises:
    """`batch` length-`n` DFTs along the lanes of `src`, into `dst`. The one
    place the algorithm is chosen, from `n` at compile time: radix-2 at a
    power of two, Bluestein otherwise. Every public transform comes here."""
    comptime if _is_power_of_two(n):
        _radix2[dtype=dtype, batch=batch, n=n, gpu=gpu, inverse=inverse](
            src_re, src_im, dst_re, dst_im, ctx
        )
    else:
        _bluestein[dtype=dtype, batch=batch, n=n, gpu=gpu, inverse=inverse](
            src_re, src_im, dst_re, dst_im, ctx
        )


def _norm_factor[norm: StaticString, inverse: Bool](size: Int) -> Float64:
    """What NumPy's `norm` asks for beyond the engine's own scaling, which
    is none forward and `1/size` inverse: `"backward"` is the engine's,
    `"ortho"` makes both directions `1/sqrt(size)`, and `"forward"` moves
    the whole `1/size` onto the forward transform."""
    comptime assert (
        norm == "backward" or norm == "ortho" or norm == "forward"
    ), 'numax.fft: norm is "backward", "ortho" or "forward"'
    comptime if norm == "backward":
        return 1.0
    elif norm == "ortho":
        return _sqrt(Float64(size)) if inverse else 1.0 / _sqrt(Float64(size))
    else:
        return Float64(size) if inverse else 1.0 / Float64(size)


def _scale_in_place[
    dtype: DType, L: TensorLayout, gpu: Bool
](mut t: Tensor[dtype, L], factor: Float64) raises:
    """`t *= factor`, one launch on `t`'s device."""
    var ctx = t.context()
    var ptr = t.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var f = Scalar[dtype](factor)

    @always_inline
    def scale[w: Int, alignment: Int = 1](coord: Coord) {var ptr, var f}:
        var i = coord_to_index_list(coord)[0]
        ptr[unsafe_offset=i] = ptr[unsafe_offset=i] * f

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        scale, Coord(t.size()), ctx
    )
    ctx.synchronize()


def _normed[
    dtype: DType,
    L: TensorLayout,
    //,
    norm: StaticString,
    inverse: Bool,
    gpu: Bool,
](var x: Tuple[Tensor[dtype, L], Tensor[dtype, L]], size: Int) raises -> Tuple[
    Tensor[dtype, L], Tensor[dtype, L]
]:
    """A transform's complex result under `norm`: returned as it is for
    `"backward"`, and scaled in place, one launch per half, otherwise."""
    comptime if norm != "backward":
        var factor = _norm_factor[norm, inverse](size)
        _scale_in_place[gpu=gpu](x[0], factor)
        _scale_in_place[gpu=gpu](x[1], factor)
    return x^


def _normed[
    dtype: DType,
    L: TensorLayout,
    //,
    norm: StaticString,
    inverse: Bool,
    gpu: Bool,
](var x: Tensor[dtype, L], size: Int) raises -> Tensor[dtype, L]:
    """`_normed` for a real result: `irfft` and its N-d forms."""
    comptime if norm != "backward":
        _scale_in_place[gpu=gpu](x, _norm_factor[norm, inverse](size))
    return x^


def _dft1[
    dtype: DType, n: Int, gpu: Bool, inverse: Bool
](var x: Spectrum[dtype, n]) raises -> Spectrum[dtype, n]:
    """A single length-`n` transform: the engine at `batch = 1`."""
    var ctx = x[0].context()
    var re = Static[dtype, n]._uninitialized(ctx)
    var im = Static[dtype, n]._uninitialized(ctx)
    _dft[dtype=dtype, batch=1, n=n, gpu=gpu, inverse=inverse](
        _as_matrix[rows=1, cols=n](x[0]),
        _as_matrix[rows=1, cols=n](x[1]),
        _as_matrix[rows=1, cols=n](re),
        _as_matrix[rows=1, cols=n](im),
        ctx,
    )
    _ = x^
    return (re^, im^)


def _dft2[
    dtype: DType, rows: Int, cols: Int, gpu: Bool, inverse: Bool
](var x: Spectrum[dtype, rows, cols]) raises -> Spectrum[dtype, rows, cols]:
    """The 2-D transform: the engine along every row, then along every
    column of the result through a transposed view of the same buffer."""
    var ctx = x[0].context()
    var mid_re = Static[dtype, rows, cols]._uninitialized(ctx)
    var mid_im = Static[dtype, rows, cols]._uninitialized(ctx)
    _dft[dtype=dtype, batch=rows, n=cols, gpu=gpu, inverse=inverse](
        _as_matrix[rows=rows, cols=cols](x[0]),
        _as_matrix[rows=rows, cols=cols](x[1]),
        _as_matrix[rows=rows, cols=cols](mid_re),
        _as_matrix[rows=rows, cols=cols](mid_im),
        ctx,
    )
    var re = Static[dtype, rows, cols]._uninitialized(ctx)
    var im = Static[dtype, rows, cols]._uninitialized(ctx)
    _dft[dtype=dtype, batch=cols, n=rows, gpu=gpu, inverse=inverse](
        _as_matrix[rows=rows, cols=cols](mid_re).transpose(),
        _as_matrix[rows=rows, cols=cols](mid_im).transpose(),
        _as_matrix[rows=rows, cols=cols](re).transpose(),
        _as_matrix[rows=rows, cols=cols](im).transpose(),
        ctx,
    )
    _ = x^
    _ = mid_re^
    _ = mid_im^
    return (re^, im^)


def fft[
    dtype: DType,
    n: Int,
    gpu: Optional[Bool] = None,
    norm: StaticString = "backward",
](var x: Spectrum[dtype, n]) raises -> Spectrum[dtype, n] where (
    dtype.is_floating_point() and n > 0
):
    """The forward transform of the complex sequence `x`,
    unnormalized. `numpy.fft.fft`, returned as a real/imaginary pair.

    When `gpu` is omitted (`None`), runs on `x`'s own device automatically.
    """
    comptime if gpu:
        return _normed[norm, False, gpu.value()](
            _dft1[gpu=gpu.value(), inverse=False](x^), n
        )
    else:
        comptime if _can_auto_gpu[dtype]():
            if not x[0].on_host():
                return _normed[norm, False, True](
                    _dft1[gpu=True, inverse=False](x^), n
                )
        return _normed[norm, False, False](
            _dft1[gpu=False, inverse=False](x^), n
        )


def ifft[
    dtype: DType,
    n: Int,
    gpu: Optional[Bool] = None,
    norm: StaticString = "backward",
](var x: Spectrum[dtype, n]) raises -> Spectrum[dtype, n] where (
    dtype.is_floating_point() and n > 0
):
    """The inverse transform of `x`, normalized by `1/n`.
    `numpy.fft.ifft`.

    When `gpu` is omitted (`None`), runs on `x`'s own device automatically.
    """
    comptime if gpu:
        return _normed[norm, True, gpu.value()](
            _dft1[gpu=gpu.value(), inverse=True](x^), n
        )
    else:
        comptime if _can_auto_gpu[dtype]():
            if not x[0].on_host():
                return _normed[norm, True, True](
                    _dft1[gpu=True, inverse=True](x^), n
                )
        return _normed[norm, True, False](_dft1[gpu=False, inverse=True](x^), n)


def rfft[
    dtype: DType,
    n: Int,
    gpu: Optional[Bool] = None,
    norm: StaticString = "backward",
](var x: Static[dtype, n]) raises -> Spectrum[dtype, n // 2 + 1] where (
    dtype.is_floating_point() and n > 0
):
    """The forward transform of a **real** sequence, returning the half
    spectrum `X[0..n/2]`. `numpy.fft.rfft`.

    When `gpu` is omitted (`None`), runs on `x`'s own device automatically.
    """
    comptime if gpu:
        return _normed[norm, False, gpu.value()](_rfft[gpu=gpu.value()](x^), n)
    else:
        comptime if _can_auto_gpu[dtype]():
            if not x.on_host():
                return _normed[norm, False, True](_rfft[gpu=True](x^), n)
        return _normed[norm, False, False](_rfft[gpu=False](x^), n)


def _rfft[
    dtype: DType, n: Int, gpu: Bool
](var x: Static[dtype, n]) raises -> Spectrum[
    dtype, n // 2 + 1
] where dtype.is_floating_point():
    """`rfft` without its `where` clause, for callers inside numax whose
    `n` is a compile-time expression the prover cannot evaluate --
    `next_fast_len(m + k - 1)` in `numax.signal.fftconvolve`."""
    comptime keep = n // 2 + 1
    var ctx = x.context()

    # Half-length complex FFT for even n >= 2: pack x[2k] + i*x[2k+1] into
    # length m = n // 2, run one length-m complex FFT, and unpack X[0..m].
    comptime if n >= 2 and n % 2 == 0:
        comptime m = n // 2
        var z_re = Static[dtype, m]._uninitialized(ctx)
        var z_im = Static[dtype, m]._uninitialized(ctx)
        var xv = x.tile().as_unsafe_any_origin()
        var zrv = z_re.tile().as_unsafe_any_origin()
        var ziv = z_im.tile().as_unsafe_any_origin()

        @always_inline
        def pack[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var xv, var zrv, var ziv}:
            var k = coord_to_index_list(coord)[0]
            zrv.store[1](Coord(k), xv[Coord(2 * k)])
            ziv.store[1](Coord(k), xv[Coord(2 * k + 1)])

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            pack, Coord(m), ctx
        )
        _ = x^

        var Z = _dft1[gpu=gpu, inverse=False]((z_re^, z_im^))
        var re = Static[dtype, keep]._uninitialized(ctx)
        var im = Static[dtype, keep]._uninitialized(ctx)
        var zr = Z[0].tile().as_unsafe_any_origin()
        var zi = Z[1].tile().as_unsafe_any_origin()
        var hre = re.tile()
        var him = im.tile()
        comptime two_pi_over_n = Scalar[dtype](
            -6.283185307179586476925286766559 / Float64(n)
        )

        @always_inline
        def unpack[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var zr, var zi, var hre, var him}:
            var k = coord_to_index_list(coord)[0]
            if k == 0:
                hre.store[1](Coord(0), zr[Coord(0)] + zi[Coord(0)])
                him.store[1](Coord(0), Scalar[dtype](0))
            elif k == m:
                hre.store[1](Coord(m), zr[Coord(0)] - zi[Coord(0)])
                him.store[1](Coord(m), Scalar[dtype](0))
            else:
                var mk = m - k
                var half = Scalar[dtype](0.5)
                var zrk = zr[Coord(k)]
                var zik = zi[Coord(k)]
                var zrm = zr[Coord(mk)]
                var zim = zi[Coord(mk)]
                var er = half * (zrk + zrm)
                var ei = half * (zik - zim)
                var or_ = half * (zik + zim)
                var oi = -half * (zrk - zrm)
                var ang = two_pi_over_n * Scalar[dtype](k)
                var wr = _cos(ang)
                var wi = _sin(ang)
                hre.store[1](Coord(k), er + wr * or_ - wi * oi)
                him.store[1](Coord(k), ei + wr * oi + wi * or_)

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            unpack, Coord(keep), ctx
        )
        ctx.synchronize()
        _ = Z^
        return (re^, im^)

    var imag = zeros[dtype, n](ctx)
    var full = _dft1[gpu=gpu, inverse=False]((x^, imag^))

    var re = Static[dtype, keep]._uninitialized(ctx)
    var im = Static[dtype, keep]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var fre = full[0].tile().as_unsafe_any_origin()
    var fim = full[1].tile().as_unsafe_any_origin()
    var hre = re.tile()
    var him = im.tile()

    @always_inline
    def truncate[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var fre, var fim, var hre, var him}:
        var i = coord_to_index_list(coord)[0]
        hre.store[1](Coord(i), fre[Coord(i)])
        him.store[1](Coord(i), fim[Coord(i)])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        truncate, Coord(keep), ctx
    )
    ctx.synchronize()

    # `tile()` erases the origin, so `full` is not kept alive by `fre`/`fim`
    # and its buffers would be freed while `truncate` still reads them.
    _ = full^

    return (re^, im^)


def _irfft_impl[
    dtype: DType,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, keep]) raises -> Static[
    dtype, n
] where dtype.is_floating_point():
    """The inverse of `rfft`: the real sequence of length `n` whose half
    spectrum is `x`. `numpy.fft.irfft(x, n)`.

    `n` cannot be read off the half spectrum -- `n // 2 + 1` is the same for
    `n` and `n - 1` -- so it is a parameter with NumPy's default, the even
    length `2 * (keep - 1)`; an odd-length signal is recovered with
    `irfft[n=7](x)`, as NumPy's `n=` argument does it. An `n` the half
    spectrum could not have come from is still a compile error, but through
    `comptime assert` in the body rather than a `where` clause: `keep`
    arrives from `rfft`'s return type as the unevaluated expression `n // 2
    + 1`, and the `where` prover cannot evaluate `//`.

    The missing half is rebuilt by conjugate symmetry, `X[n-k] = conj(X[k])`,
    in one gather kernel rather than stored; the inverse engine then runs
    on the full spectrum and the real half of its result is the answer.
    For a spectrum that really is conjugate-symmetric the imaginary half is
    zero to rounding, and dropping it is what makes `irfft(rfft(x)) == x`.
    Handed a half spectrum that is not, this returns the transform of its
    symmetrized version, silently, as NumPy does -- the imaginary parts of
    bins `0` and `n/2` are the information that has nowhere to go.

    Parameters:
        dtype: The floating-point element type of `x`.
        keep: The number of half-spectrum bins in `x`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output length, `2 * keep - 2` (the default) or `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The half spectrum as a `(real, imaginary)` pair of length `keep`.

    Returns:
        The real length-`n` sequence, scaled by `1/n`.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    comptime assert n == 2 * keep - 2 or n == 2 * keep - 1, (
        "irfft: a half spectrum of `keep` bins comes from a signal of length"
        " 2 * keep - 2 or 2 * keep - 1"
    )
    var ctx = x[0].context()

    # Half-length inverse complex FFT for even n = 2 * (keep - 1) >= 2.
    comptime if n >= 2 and n % 2 == 0:
        comptime m = n // 2
        var Z_re = Static[dtype, m]._uninitialized(ctx)
        var Z_im = Static[dtype, m]._uninitialized(ctx)
        var hre = x[0].tile().as_unsafe_any_origin()
        var him = x[1].tile().as_unsafe_any_origin()
        var zrv = Z_re.tile()
        var ziv = Z_im.tile()
        comptime two_pi_over_n = Scalar[dtype](
            6.283185307179586476925286766559 / Float64(n)
        )

        @always_inline
        def pack_inv[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var hre, var him, var zrv, var ziv}:
            var k = coord_to_index_list(coord)[0]
            var half = Scalar[dtype](0.5)
            if k == 0:
                var a = hre[Coord(0)]
                var b = hre[Coord(m)]
                zrv.store[1](Coord(0), half * (a + b))
                ziv.store[1](Coord(0), half * (a - b))
            else:
                var mk = m - k
                var xrk = hre[Coord(k)]
                var xik = him[Coord(k)]
                var xrm = hre[Coord(mk)]
                var xim = him[Coord(mk)]
                var er = half * (xrk + xrm)
                var ei = half * (xik - xim)
                var dr = half * (xrk - xrm)
                var di = half * (xik + xim)
                var ang = two_pi_over_n * Scalar[dtype](k)
                var wr = _cos(ang)
                var wi = _sin(ang)
                var or_ = dr * wr - di * wi
                var oi = dr * wi + di * wr
                zrv.store[1](Coord(k), er - oi)
                ziv.store[1](Coord(k), ei + or_)

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            pack_inv, Coord(m), ctx
        )
        _ = x^

        var z_re = Static[dtype, m]._uninitialized(ctx)
        var z_im = Static[dtype, m]._uninitialized(ctx)
        _dft[dtype=dtype, batch=1, n=m, gpu=gpu, inverse=True](
            _as_matrix[rows=1, cols=m](Z_re),
            _as_matrix[rows=1, cols=m](Z_im),
            _as_matrix[rows=1, cols=m](z_re),
            _as_matrix[rows=1, cols=m](z_im),
            ctx,
        )
        _ = Z_re^
        _ = Z_im^

        var out = Static[dtype, n]._uninitialized(ctx)
        var zr2 = z_re.tile().as_unsafe_any_origin()
        var zi2 = z_im.tile().as_unsafe_any_origin()
        var ov = out.tile()

        @always_inline
        def unpack_inv[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var zr2, var zi2, var ov}:
            var k = coord_to_index_list(coord)[0]
            ov.store[1](Coord(2 * k), zr2[Coord(k)])
            ov.store[1](Coord(2 * k + 1), zi2[Coord(k)])

        elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
            unpack_inv, Coord(m), ctx
        )
        ctx.synchronize()
        _ = z_re^
        _ = z_im^
        return _normed[norm, True, gpu](out^, n)

    var full_re = Static[dtype, n]._uninitialized(ctx)
    var full_im = Static[dtype, n]._uninitialized(ctx)
    # The two halves of a `Spectrum` share the tuple's origin, so their
    # tracked views read as aliasing when a body captures both; erase to
    # `MutAnyOrigin`, which is the type the kernels take anyway. The owner
    # outlives every launch below.
    var hre = x[0].tile().as_unsafe_any_origin()
    var him = x[1].tile().as_unsafe_any_origin()
    var fre = full_re.tile()
    var fim = full_im.tile()

    @always_inline
    def mirror[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var hre, var him, var fre, var fim}:
        var i = coord_to_index_list(coord)[0]
        var src = i if i < keep else n - i
        var sign = Scalar[dtype](1) if i < keep else Scalar[dtype](-1)
        fre.store[1](Coord(i), hre[Coord(src)])
        fim.store[1](Coord(i), sign * him[Coord(src)])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        mirror, Coord(n), ctx
    )

    var re = Static[dtype, n]._uninitialized(ctx)
    var im = Static[dtype, n]._uninitialized(ctx)
    _dft[dtype=dtype, batch=1, n=n, gpu=gpu, inverse=True](
        _as_matrix[rows=1, cols=n](full_re),
        _as_matrix[rows=1, cols=n](full_im),
        _as_matrix[rows=1, cols=n](re),
        _as_matrix[rows=1, cols=n](im),
        ctx,
    )

    # `mirror` read `x` through origin-erased views; keep it alive past the
    # launch that read it, the way every driver here pins its inputs.
    _ = x^
    _ = full_re^
    _ = full_im^
    _ = im^
    return _normed[norm, True, gpu](re^, n)


def irfft[
    dtype: DType,
    keep: Int,
    gpu: Optional[Bool] = None,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, keep]) raises -> Static[
    dtype, n
] where dtype.is_floating_point():
    """The inverse of `rfft`: the real sequence of length `n` whose half
    spectrum is `x`. `numpy.fft.irfft(x, n)`.

    When `gpu` is omitted (`None`), runs on `x`'s own device automatically.
    """
    comptime if gpu:
        return _irfft_impl[dtype, keep, gpu.value(), n, norm](x^)
    else:
        comptime if _can_auto_gpu[dtype]():
            if not x[0].on_host():
                return _irfft_impl[dtype, keep, True, n, norm](x^)
        return _irfft_impl[dtype, keep, False, n, norm](x^)


def fft[
    dtype: DType,
    n: Int,
    gpu: Optional[Bool] = None,
    norm: StaticString = "backward",
](var x: StaticComplex[dtype, n]) raises -> StaticComplex[dtype, n] where (
    dtype.is_floating_point() and n > 0
):
    """Forward 1-D FFT on a first-class `StaticComplex[dtype, n]`, returning a
    `StaticComplex[dtype, n]` on `x`'s device."""
    var re, im = fft[dtype, n, gpu, norm](x^.unpack())
    return StaticComplex[dtype, n](re^, im^)


def ifft[
    dtype: DType,
    n: Int,
    gpu: Optional[Bool] = None,
    norm: StaticString = "backward",
](var x: StaticComplex[dtype, n]) raises -> StaticComplex[dtype, n] where (
    dtype.is_floating_point() and n > 0
):
    """Inverse 1-D FFT on a first-class `StaticComplex[dtype, n]`, returning a
    `StaticComplex[dtype, n]` on `x`'s device."""
    var re, im = ifft[dtype, n, gpu, norm](x^.unpack())
    return StaticComplex[dtype, n](re^, im^)


def irfft[
    dtype: DType,
    keep: Int,
    gpu: Optional[Bool] = None,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: StaticComplex[dtype, keep]) raises -> Static[
    dtype, n
] where dtype.is_floating_point():
    """Inverse real 1-D FFT accepting a half-spectrum `StaticComplex[dtype, keep]`.
    """
    return irfft[dtype, keep, gpu, n, norm](x^.unpack())


comptime _MIRRORED_NORM[norm: StaticString]: StaticString = (
    "forward" if norm
    == "backward" else ("backward" if norm == "forward" else norm)
)
"""The `norm` that makes `irfft` into `hfft` (and `rfft` into `ihfft`): the
Hermitian pair runs the transforms in the other direction, so what is
unscaled on one side is scaled on the other."""


def hfft[
    dtype: DType,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, keep]) raises -> Static[
    dtype, n
] where dtype.is_floating_point():
    """The FFT of a signal with Hermitian symmetry, given its first half:
    a real spectrum of length `n`. `numpy.fft.hfft(x, n)`.

    `irfft` of the conjugate with the normalization mirrored, NumPy's own
    definition: under `"backward"` it is unscaled, as a forward transform
    is. `n` is the output length, `2 * (keep - 1)` by default or
    `2 * keep - 1` for an odd one.

    Parameters:
        dtype: The floating-point element type of `x`.
        keep: The number of half-signal samples in `x`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output length, `2 * keep - 2` (the default) or `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none here,
            `1/n` on `ihfft`), `"ortho"` or `"forward"`.

    Args:
        x: The first half of the Hermitian signal as a `(real, imaginary)`
            pair.

    Returns:
        The real length-`n` spectrum.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    _scale_in_place[gpu=gpu](x[1], -1.0)
    return irfft[gpu=gpu, n=n, norm=_MIRRORED_NORM[norm]](x^)


def ihfft[
    dtype: DType, n: Int, gpu: Bool = False, norm: StaticString = "backward"
](var x: Static[dtype, n]) raises -> Spectrum[dtype, n // 2 + 1] where (
    dtype.is_floating_point() and n > 0
):
    """The inverse of `hfft`: the first half of the Hermitian signal whose
    real spectrum is `x`. `numpy.fft.ihfft`.

    The conjugate of `rfft` with the normalization mirrored, so under
    `"backward"` it carries the `1/n` an inverse does and
    `hfft(ihfft(x)) == x`.

    Parameters:
        dtype: The floating-point element type of `x`.
        n: The length of the real spectrum.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: `1/n` here,
            none on `hfft`), `"ortho"` or `"forward"`.

    Args:
        x: The real spectrum.

    Returns:
        The half signal as a `(real, imaginary)` pair of length `n // 2 + 1`.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    var out = rfft[gpu=gpu, norm=_MIRRORED_NORM[norm]](x^)
    _scale_in_place[gpu=gpu](out[1], -1.0)
    return out^


def fft2[
    dtype: DType,
    rows: Int,
    cols: Int,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: Spectrum[dtype, rows, cols]) raises -> Spectrum[
    dtype, rows, cols
] where (dtype.is_floating_point() and rows > 0 and cols > 0):
    """The 2-D transform of a `rows x cols` complex image, unnormalized.
    `numpy.fft.fft2`.

    Row-column decomposition: every row is transformed, then every column
    of the result. The 2-D DFT separates exactly, so this is the definition
    evaluated in the cheaper order -- `rows + cols` transforms rather than
    one of length `rows * cols` -- not an approximation. Rectangular, where
    `numax.fft.fft2` is square only: the column pass runs the same
    engine over a transposed view of the same buffer, so a second extent
    costs a second twiddle table and nothing else. Either extent may be any
    length; each axis picks radix-2 or Bluestein on its own.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows, any `rows > 0`.
        cols: The number of columns, any `cols > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The `rows x cols` image as a `(real, imaginary)` pair.

    Returns:
        The `rows x cols` 2-D spectrum as a `(real, imaginary)` pair.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _normed[norm, False, gpu](
        _dft2[gpu=gpu, inverse=False](x^), rows * cols
    )


def ifft2[
    dtype: DType,
    rows: Int,
    cols: Int,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: Spectrum[dtype, rows, cols]) raises -> Spectrum[
    dtype, rows, cols
] where (dtype.is_floating_point() and rows > 0 and cols > 0):
    """The inverse of `fft2`, normalized by `1/(rows * cols)`.
    `numpy.fft.ifft2`.

    The inverse engine along both axes; each pass contributes its own
    `1/extent` and the two compose to the full normalization, so
    `ifft2(fft2(x))` returns `x` to rounding.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows, any `rows > 0`.
        cols: The number of columns, any `cols > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The `rows x cols` spectrum as a `(real, imaginary)` pair.

    Returns:
        The `rows x cols` image, scaled by `1/(rows * cols)`, as a
        `(real, imaginary)` pair.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _normed[norm, True, gpu](
        _dft2[gpu=gpu, inverse=True](x^), rows * cols
    )


def rfft2[
    dtype: DType,
    rows: Int,
    cols: Int,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: Static[dtype, rows, cols]) raises -> Spectrum[
    dtype, rows, cols // 2 + 1
] where (dtype.is_floating_point() and rows > 0 and cols > 0):
    """The 2-D transform of a **real** image, keeping the half spectrum
    along the last axis: `rows x (cols/2 + 1)`. `numpy.fft.rfft2`.

    `rfft` along every row, then a full `fft` down every column of the
    kept half -- NumPy's order, and the one that does the least work:
    the row pass is real-input so its second half is redundant, and
    dropping it *before* the column pass halves that pass too. The column
    transforms are complex, so nothing further is dropped; the result is
    exactly the first `cols/2 + 1` columns of `fft2` on the same image.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows, any `rows > 0`.
        cols: The number of columns, any `cols > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The real `rows x cols` image.

    Returns:
        The `rows x (cols // 2 + 1)` half spectrum as a `(real, imaginary)`
        pair.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    comptime keep = cols // 2 + 1
    var ctx = x.context()
    var imag = zeros[dtype, rows, cols](ctx)

    var full_re = Static[dtype, rows, cols]._uninitialized(ctx)
    var full_im = Static[dtype, rows, cols]._uninitialized(ctx)
    _dft[dtype=dtype, batch=rows, n=cols, gpu=gpu, inverse=False](
        _as_matrix[rows=rows, cols=cols](x),
        _as_matrix[rows=rows, cols=cols](imag),
        _as_matrix[rows=rows, cols=cols](full_re),
        _as_matrix[rows=rows, cols=cols](full_im),
        ctx,
    )

    var half_re = Static[dtype, rows, keep]._uninitialized(ctx)
    var half_im = Static[dtype, rows, keep]._uninitialized(ctx)
    var fre = full_re.tile()
    var fim = full_im.tile()
    var hre = half_re.tile()
    var him = half_im.tile()

    @always_inline
    def truncate[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var fre, var fim, var hre, var him}:
        var idx = coord_to_index_list(coord)
        var c = Coord(idx[0], idx[1])
        hre.store[1](c, fre[c])
        him.store[1](c, fim[c])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        truncate, Coord(rows, keep), ctx
    )

    var re = Static[dtype, rows, keep]._uninitialized(ctx)
    var im = Static[dtype, rows, keep]._uninitialized(ctx)
    _dft[dtype=dtype, batch=keep, n=rows, gpu=gpu, inverse=False](
        _as_matrix[rows=rows, cols=keep](half_re).transpose(),
        _as_matrix[rows=rows, cols=keep](half_im).transpose(),
        _as_matrix[rows=rows, cols=keep](re).transpose(),
        _as_matrix[rows=rows, cols=keep](im).transpose(),
        ctx,
    )

    _ = x^
    _ = imag^
    _ = full_re^
    _ = full_im^
    _ = half_re^
    _ = half_im^
    return _normed[norm, False, gpu]((re^, im^), rows * cols)


comptime _Pair[dtype: DType, L: TensorLayout] = Tuple[
    Tensor[dtype, L], Tensor[dtype, L]
]
"""`Spectrum` spelled over a layout rather than a shape, so a routine of
any rank can infer the shape from its argument: a variadic `*dims` does
not infer through `Static`. `Spectrum[dtype, *dims]` is this type at
`Static`'s layout."""


def _dftn[
    dtype: DType, L: TensorLayout, gpu: Bool, inverse: Bool
](var x: _Pair[dtype, L]) raises -> _Pair[dtype, L]:
    """The transform along every axis of a rank-`L.rank` array.

    One engine pass per axis, always along the last axis of the current
    layout: pass `s` reads the buffer as `batch x n` rows, `n` the extent
    being transformed, and writes through the transpose of an `n x batch`
    view of the other buffer. That write rotates the axes -- the one just
    transformed becomes the first -- so the next pass finds the next axis
    last, and after one pass per axis the order is the original again. No
    pass moves data without transforming it."""
    comptime rank = L.rank
    comptime total = L.static_product
    var ctx = x[0].context()
    var layout = x[0].tile().layout
    var a_re = Tensor[dtype, L]._uninitialized(ctx, layout)
    var a_im = Tensor[dtype, L]._uninitialized(ctx, layout)
    var b_re = Tensor[dtype, L]._uninitialized(ctx, layout)
    var b_im = Tensor[dtype, L]._uninitialized(ctx, layout)
    comptime for s in range(rank):
        comptime n = L.static_shape[rank - 1 - s]
        comptime batch = total // n
        comptime if s == 0:
            _dft[dtype=dtype, batch=batch, n=n, gpu=gpu, inverse=inverse](
                _as_matrix[rows=batch, cols=n](x[0]),
                _as_matrix[rows=batch, cols=n](x[1]),
                _as_matrix[rows=n, cols=batch](a_re).transpose(),
                _as_matrix[rows=n, cols=batch](a_im).transpose(),
                ctx,
            )
        else:
            _dft[dtype=dtype, batch=batch, n=n, gpu=gpu, inverse=inverse](
                _as_matrix[rows=batch, cols=n](a_re),
                _as_matrix[rows=batch, cols=n](a_im),
                _as_matrix[rows=n, cols=batch](b_re).transpose(),
                _as_matrix[rows=n, cols=batch](b_im).transpose(),
                ctx,
            )
            swap(a_re, b_re)
            swap(a_im, b_im)
    _ = x^
    _ = b_re^
    _ = b_im^
    return (a_re^, a_im^)


def fftn[
    dtype: DType,
    L: TensorLayout,
    //,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: _Pair[dtype, L]) raises -> _Pair[dtype, L] where (
    dtype.is_floating_point() and L.all_dims_known and L.static_product > 0
):
    """The transform along every axis of a complex array of any rank,
    unnormalized. `numpy.fft.fftn`.

    The N-d DFT separates, so it is one 1-D transform per axis in turn; each
    axis picks radix-2 or Bluestein by its own extent. At rank 2 this is
    `fft2`, and at rank 1 `fft`. Every pass reads the current last axis and
    writes through a transposed view, which rotates the axes so the next
    one is last -- the transpose rides on the transform's own stores, so
    there are exactly `rank` engine runs and no copy between them.

    Parameters:
        dtype: The floating-point element type of `x`, inferred.
        L: The compile-time layout of both halves, inferred; any rank.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The complex array as a `(real, imaginary)` pair.

    Returns:
        The N-d spectrum at `x`'s shape as a `(real, imaginary)` pair.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _normed[norm, False, gpu](
        _dftn[dtype, L, gpu, False](x^), L.static_product
    )


def ifftn[
    dtype: DType,
    L: TensorLayout,
    //,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: _Pair[dtype, L]) raises -> _Pair[dtype, L] where (
    dtype.is_floating_point() and L.all_dims_known and L.static_product > 0
):
    """The inverse of `fftn`, normalized by `1 / size`. `numpy.fft.ifftn`.

    The inverse engine along every axis, each pass contributing its own
    `1/extent`, so `ifftn(fftn(x))` returns `x` to rounding.

    Parameters:
        dtype: The floating-point element type of `x`, inferred.
        L: The compile-time layout of both halves, inferred; any rank.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The N-d spectrum as a `(real, imaginary)` pair.

    Returns:
        The array at `x`'s shape, scaled by `1 / size`, as a
        `(real, imaginary)` pair.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _normed[norm, True, gpu](
        _dftn[dtype, L, gpu, True](x^), L.static_product
    )


def irfft2[
    dtype: DType,
    rows: Int,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, rows, keep]) raises -> Static[dtype, rows, n] where (
    dtype.is_floating_point() and rows > 0
):
    """The inverse of `rfft2`: the real `rows x n` image whose half
    spectrum is `x`. `numpy.fft.irfft2(x, s=(rows, n))`.

    The column transforms come first, as the inverse of `rfft2`'s last
    pass: one inverse pass down every column of the half spectrum, written
    through a row-major view so it lands transposed. The mirror that
    rebuilds each row's missing half by conjugate symmetry reads that
    transposed layout directly, and the inverse engine along the rows ends
    it; so there is no transpose pass. `n` is the output width, NumPy's
    even default `2 * (keep - 1)` or `2 * keep - 1` for an odd one, as in
    `irfft`.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows, any `rows > 0`.
        keep: The number of half-spectrum columns in `x`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output width, `2 * keep - 2` (the default) or `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The `rows x keep` half spectrum as a `(real, imaginary)` pair.

    Returns:
        The real `rows x n` image, scaled by `1 / (rows * n)`.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    comptime assert n == 2 * keep - 2 or n == 2 * keep - 1, (
        "irfft2: a half spectrum of `keep` columns comes from an image"
        " 2 * keep - 2 or 2 * keep - 1 wide"
    )
    var ctx = x[0].context()
    # Columns first, landing as `keep x rows`.
    var col_re = Static[dtype, keep, rows]._uninitialized(ctx)
    var col_im = Static[dtype, keep, rows]._uninitialized(ctx)
    _dft[dtype=dtype, batch=keep, n=rows, gpu=gpu, inverse=True](
        _as_matrix[rows=rows, cols=keep](x[0]).transpose(),
        _as_matrix[rows=rows, cols=keep](x[1]).transpose(),
        _as_matrix[rows=keep, cols=rows](col_re),
        _as_matrix[rows=keep, cols=rows](col_im),
        ctx,
    )
    var full_re = Static[dtype, rows, n]._uninitialized(ctx)
    var full_im = Static[dtype, rows, n]._uninitialized(ctx)
    _mirror_rows[dtype, rows, keep, n, gpu](col_re, col_im, full_re, full_im)
    var re = Static[dtype, rows, n]._uninitialized(ctx)
    var im = Static[dtype, rows, n]._uninitialized(ctx)
    _dft[dtype=dtype, batch=rows, n=n, gpu=gpu, inverse=True](
        _as_matrix[rows=rows, cols=n](full_re),
        _as_matrix[rows=rows, cols=n](full_im),
        _as_matrix[rows=rows, cols=n](re),
        _as_matrix[rows=rows, cols=n](im),
        ctx,
    )
    _ = x^
    _ = col_re^
    _ = col_im^
    _ = full_re^
    _ = full_im^
    _ = im^
    return _normed[norm, True, gpu](re^, rows * n)


def _mirror_rows[
    dtype: DType,
    lanes: Int,
    keep: Int,
    n: Int,
    gpu: Bool,
    H: TensorLike,
    F: TensorLike,
](half_re: H, half_im: H, mut full_re: F, mut full_im: F) raises:
    """Every lane's full length-`n` spectrum rebuilt from its `keep`-bin
    half by conjugate symmetry, `X[n-k] = conj(X[k])`, reading the half
    **bin-major** -- bin `k` of lane `b` at `k * lanes + b`, the layout a
    transposing pass leaves -- and writing the full one lane-major."""
    var ctx = full_re.context()
    var hre = half_re.tile().unsafe_ptr().unsafe_origin_cast[ImmAnyOrigin]()
    var him = half_im.tile().unsafe_ptr().unsafe_origin_cast[ImmAnyOrigin]()
    var fre = full_re.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var fim = full_im.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def mirror[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var hre, var him, var fre, var fim}:
        var f = coord_to_index_list(coord)[0]
        var b = f // n
        var i = f % n
        var src = i if i < keep else n - i
        var at = src * lanes + b
        var sign = Scalar[dtype](1) if i < keep else Scalar[dtype](-1)
        fre[unsafe_offset=f] = rebind[Scalar[F.dtype]](hre[unsafe_offset=at])
        fim[unsafe_offset=f] = rebind[Scalar[F.dtype]](
            sign * rebind[Scalar[dtype]](him[unsafe_offset=at])
        )

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        mirror, Coord(lanes * n), ctx
    )
    ctx.synchronize()


def rfftn[
    dtype: DType, n: Int, gpu: Bool = False, norm: StaticString = "backward"
](var x: Static[dtype, n]) raises -> Spectrum[dtype, n // 2 + 1] where (
    dtype.is_floating_point() and n > 0
):
    """`rfftn` at rank 1, which is `rfft`. `numpy.fft.rfftn`.

    Parameters:
        dtype: The floating-point element type of `x`.
        n: The length of the real input.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The real input sequence.

    Returns:
        The half spectrum as a `(real, imaginary)` pair of length
        `n // 2 + 1`.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    return _normed[norm, False, gpu](_rfft[gpu=gpu](x^), n)


def rfftn[
    dtype: DType,
    rows: Int,
    cols: Int,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: Static[dtype, rows, cols]) raises -> Spectrum[
    dtype, rows, cols // 2 + 1
] where (dtype.is_floating_point() and rows > 0 and cols > 0):
    """`rfftn` at rank 2, which is `rfft2`. `numpy.fft.rfftn`.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows.
        cols: The number of columns.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The real `rows x cols` image.

    Returns:
        The `rows x (cols // 2 + 1)` half spectrum as a `(real, imaginary)`
        pair.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    return rfft2[gpu=gpu, norm=norm](x^)


def rfftn[
    dtype: DType,
    d0: Int,
    d1: Int,
    d2: Int,
    gpu: Bool = False,
    norm: StaticString = "backward",
](var x: Static[dtype, d0, d1, d2]) raises -> Spectrum[
    dtype, d0, d1, d2 // 2 + 1
] where (dtype.is_floating_point() and d0 > 0 and d1 > 0 and d2 > 0):
    """The 3-D transform of a real volume, keeping the half spectrum along
    the last axis. `numpy.fft.rfftn`.

    The real-input pass along the last axis, then the complex passes over
    the other two, as `rfft2` orders it. The truncation to the kept half
    writes its result axis-rotated -- `(keep, d0, d1)` -- and each complex
    pass writes through a transposed view, so the two passes find their
    axis last and the result arrives as `(d0, d1, keep)` with no transpose
    pass.

    Parameters:
        dtype: The floating-point element type of `x`.
        d0: The first extent.
        d1: The second extent.
        d2: The last extent, the one halved.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The real `d0 x d1 x d2` volume.

    Returns:
        The `d0 x d1 x (d2 // 2 + 1)` half spectrum as a `(real, imaginary)`
        pair.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    comptime keep = d2 // 2 + 1
    comptime lanes = d0 * d1
    var ctx = x.context()
    var imag = zeros[dtype, d0, d1, d2](ctx)
    var full_re = Static[dtype, d0, d1, d2]._uninitialized(ctx)
    var full_im = Static[dtype, d0, d1, d2]._uninitialized(ctx)
    _dft[dtype=dtype, batch=lanes, n=d2, gpu=gpu, inverse=False](
        _as_matrix[rows=lanes, cols=d2](x),
        _as_matrix[rows=lanes, cols=d2](imag),
        _as_matrix[rows=lanes, cols=d2](full_re),
        _as_matrix[rows=lanes, cols=d2](full_im),
        ctx,
    )
    # The kept half, bin-major: `(keep, d0, d1)`.
    var rot_re = Static[dtype, keep, d0, d1]._uninitialized(ctx)
    var rot_im = Static[dtype, keep, d0, d1]._uninitialized(ctx)
    var fre = full_re.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var fim = full_im.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rre = rot_re.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rim = rot_im.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def keep_half[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var fre, var fim, var rre, var rim}:
        var f = coord_to_index_list(coord)[0]
        var b = f // keep
        var k = f % keep
        rre[unsafe_offset=k * lanes + b] = fre[unsafe_offset=b * d2 + k]
        rim[unsafe_offset=k * lanes + b] = fim[unsafe_offset=b * d2 + k]

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        keep_half, Coord(lanes * keep), ctx
    )
    # Axis `d1`, last of `(keep, d0, d1)`, landing as `(d1, keep, d0)`.
    var mid_re = Static[dtype, d1, keep, d0]._uninitialized(ctx)
    var mid_im = Static[dtype, d1, keep, d0]._uninitialized(ctx)
    _dft[dtype=dtype, batch=keep * d0, n=d1, gpu=gpu, inverse=False](
        _as_matrix[rows=keep * d0, cols=d1](rot_re),
        _as_matrix[rows=keep * d0, cols=d1](rot_im),
        _as_matrix[rows=d1, cols=keep * d0](mid_re).transpose(),
        _as_matrix[rows=d1, cols=keep * d0](mid_im).transpose(),
        ctx,
    )
    # Axis `d0`, last of `(d1, keep, d0)`, landing as `(d0, d1, keep)`.
    var re = Static[dtype, d0, d1, keep]._uninitialized(ctx)
    var im = Static[dtype, d0, d1, keep]._uninitialized(ctx)
    _dft[dtype=dtype, batch=d1 * keep, n=d0, gpu=gpu, inverse=False](
        _as_matrix[rows=d1 * keep, cols=d0](mid_re),
        _as_matrix[rows=d1 * keep, cols=d0](mid_im),
        _as_matrix[rows=d0, cols=d1 * keep](re).transpose(),
        _as_matrix[rows=d0, cols=d1 * keep](im).transpose(),
        ctx,
    )
    _ = x^
    _ = imag^
    _ = full_re^
    _ = full_im^
    _ = rot_re^
    _ = rot_im^
    _ = mid_re^
    _ = mid_im^
    return _normed[norm, False, gpu]((re^, im^), d0 * d1 * d2)


def irfftn[
    dtype: DType,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, keep]) raises -> Static[
    dtype, n
] where dtype.is_floating_point():
    """`irfftn` at rank 1, which is `irfft`. `numpy.fft.irfftn`.

    Parameters:
        dtype: The floating-point element type of `x`.
        keep: The number of half-spectrum bins.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output length, `2 * keep - 2` (the default) or `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The half spectrum as a `(real, imaginary)` pair.

    Returns:
        The real length-`n` sequence, scaled by `1/n`.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    return irfft[gpu=gpu, norm=norm, n=n](x^)


def irfftn[
    dtype: DType,
    rows: Int,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, rows, keep]) raises -> Static[dtype, rows, n] where (
    dtype.is_floating_point() and rows > 0
):
    """`irfftn` at rank 2, which is `irfft2`. `numpy.fft.irfftn`.

    Parameters:
        dtype: The floating-point element type of `x`.
        rows: The number of rows.
        keep: The number of half-spectrum columns.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output width, `2 * keep - 2` (the default) or `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The `rows x keep` half spectrum as a `(real, imaginary)` pair.

    Returns:
        The real `rows x n` image, scaled by `1 / (rows * n)`.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    return irfft2[gpu=gpu, norm=norm, n=n](x^)


def irfftn[
    dtype: DType,
    d0: Int,
    d1: Int,
    keep: Int,
    gpu: Bool = False,
    n: Int = 2 * (keep - 1),
    norm: StaticString = "backward",
](var x: Spectrum[dtype, d0, d1, keep]) raises -> Static[
    dtype, d0, d1, n
] where (dtype.is_floating_point() and d0 > 0 and d1 > 0):
    """The inverse of the 3-D `rfftn`: the real `d0 x d1 x n` volume whose
    half spectrum is `x`. `numpy.fft.irfftn(x, s=(d0, d1, n))`.

    `rfftn` run backwards: the inverse complex passes over the first two
    axes, then the conjugate-symmetric mirror of the last axis and its
    inverse. The first pass reads axis `d0` as the columns of a
    `d0 x (d1 keep)` matrix and the second reads `d1` the same way, each
    writing row-major so the layout rotates to `(keep, d0, d1)`; the mirror
    reads that bin-major layout directly. So there is no transpose pass.

    Parameters:
        dtype: The floating-point element type of `x`.
        d0: The first extent.
        d1: The second extent.
        keep: The number of half-spectrum bins along the last axis.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.
        n: The output's last extent, `2 * keep - 2` (the default) or
            `2 * keep - 1`.
        norm: The scaling, NumPy's `"backward"` (the default: none on the
            forward transform, `1/n` on the inverse), `"ortho"` (`1/sqrt(n)`
            both ways) or `"forward"` (`1/n` on the forward transform).

    Args:
        x: The `d0 x d1 x keep` half spectrum as a `(real, imaginary)` pair.

    Returns:
        The real `d0 x d1 x n` volume, scaled by `1 / (d0 * d1 * n)`.

    Raises:
        If allocating a buffer or launching a kernel fails.
    """
    comptime assert n == 2 * keep - 2 or n == 2 * keep - 1, (
        "irfftn: a half spectrum of `keep` bins comes from a last axis of"
        " 2 * keep - 2 or 2 * keep - 1"
    )
    comptime lanes = d0 * d1
    var ctx = x[0].context()
    # Axis `d0`: columns of `d0 x (d1 keep)`, landing as `(d1, keep, d0)`.
    var mid_re = Static[dtype, d1, keep, d0]._uninitialized(ctx)
    var mid_im = Static[dtype, d1, keep, d0]._uninitialized(ctx)
    _dft[dtype=dtype, batch=d1 * keep, n=d0, gpu=gpu, inverse=True](
        _as_matrix[rows=d0, cols=d1 * keep](x[0]).transpose(),
        _as_matrix[rows=d0, cols=d1 * keep](x[1]).transpose(),
        _as_matrix[rows=d1 * keep, cols=d0](mid_re),
        _as_matrix[rows=d1 * keep, cols=d0](mid_im),
        ctx,
    )
    # Axis `d1`: columns of `d1 x (keep d0)`, landing as `(keep, d0, d1)`.
    var rot_re = Static[dtype, keep, d0, d1]._uninitialized(ctx)
    var rot_im = Static[dtype, keep, d0, d1]._uninitialized(ctx)
    _dft[dtype=dtype, batch=keep * d0, n=d1, gpu=gpu, inverse=True](
        _as_matrix[rows=d1, cols=keep * d0](mid_re).transpose(),
        _as_matrix[rows=d1, cols=keep * d0](mid_im).transpose(),
        _as_matrix[rows=keep * d0, cols=d1](rot_re),
        _as_matrix[rows=keep * d0, cols=d1](rot_im),
        ctx,
    )
    var full_re = Static[dtype, d0, d1, n]._uninitialized(ctx)
    var full_im = Static[dtype, d0, d1, n]._uninitialized(ctx)
    _mirror_rows[dtype, lanes, keep, n, gpu](rot_re, rot_im, full_re, full_im)
    var re = Static[dtype, d0, d1, n]._uninitialized(ctx)
    var im = Static[dtype, d0, d1, n]._uninitialized(ctx)
    _dft[dtype=dtype, batch=lanes, n=n, gpu=gpu, inverse=True](
        _as_matrix[rows=lanes, cols=n](full_re),
        _as_matrix[rows=lanes, cols=n](full_im),
        _as_matrix[rows=lanes, cols=n](re),
        _as_matrix[rows=lanes, cols=n](im),
        ctx,
    )
    _ = x^
    _ = mid_re^
    _ = mid_im^
    _ = rot_re^
    _ = rot_im^
    _ = full_re^
    _ = full_im^
    _ = im^
    return _normed[norm, True, gpu](re^, d0 * d1 * n)


def _rolled[
    dtype: DType, n: Int, gpu: Bool
](var x: Static[dtype, n], offset: Int) raises -> Static[dtype, n]:
    """`out[i] = x[(i + offset) % n]`: the cyclic shift both `fftshift`s
    are, one gather launch."""
    var ctx = x.context()
    var out = Static[dtype, n]._uninitialized(ctx)
    var src = x.tile()
    var dst = out.tile()
    var shift = offset

    @always_inline
    def gather[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var src, var dst, var shift}:
        var i = coord_to_index_list(coord)[0]
        dst.store[1](Coord(i), src[Coord((i + shift) % n)])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        gather, Coord(n), ctx
    )
    ctx.synchronize()
    _ = x^
    return out^


def _rolled2[
    dtype: DType, rows: Int, cols: Int, gpu: Bool
](
    var x: Static[dtype, rows, cols], row_offset: Int, col_offset: Int
) raises -> Static[dtype, rows, cols]:
    """The rank-2 `_rolled`: both axes shifted cyclically in one gather."""
    var ctx = x.context()
    var out = Static[dtype, rows, cols]._uninitialized(ctx)
    var src = x.tile()
    var dst = out.tile()
    var di = row_offset
    var dj = col_offset

    @always_inline
    def gather[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var src, var dst, var di, var dj}:
        var idx = coord_to_index_list(coord)
        var i = idx[0]
        var j = idx[1]
        dst.store[1](Coord(i, j), src[Coord((i + di) % rows, (j + dj) % cols)])

    elementwise[simd_width=1, target="gpu" if gpu else "cpu"](
        gather, Coord(rows, cols), ctx
    )
    ctx.synchronize()
    _ = x^
    return out^


def fftshift[
    dtype: DType, n: Int, gpu: Bool = False
](var x: Static[dtype, n]) raises -> Static[dtype, n] where n > 0:
    """`x` rotated so the zero-frequency bin sits in the middle, which is
    how a spectrum is plotted. `numpy.fft.fftshift`.

    Takes one real tensor, not a `Spectrum`, because that is what NumPy's
    takes too: the canonical call is `fftshift(fftfreq(n))`, and a
    spectrum's two halves are shifted by calling this on each. Bin `k`
    lands at `(k + n // 2) % n`, so for odd `n` this and `ifftshift` are
    different rotations and only `ifftshift` undoes it.

    Parameters:
        dtype: The element type of `x`.
        n: The length of `x`, any `n > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.

    Args:
        x: The length-`n` sequence to rotate, typically one half of a
            spectrum or an `fftfreq` grid.

    Returns:
        `x` rotated left by `(n + 1) // 2`, zero frequency in the middle.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _rolled[gpu=gpu](x^, (n + 1) // 2)


def fftshift[
    dtype: DType, rows: Int, cols: Int, gpu: Bool = False
](var x: Static[dtype, rows, cols]) raises -> Static[dtype, rows, cols] where (
    rows > 0 and cols > 0
):
    """`fftshift` over both axes of a matrix -- NumPy's default for a 2-D
    input, so `fftshift(fft2(image))` puts DC at the center pixel.

    Parameters:
        dtype: The element type of `x`.
        rows: The number of rows, any `rows > 0`.
        cols: The number of columns, any `cols > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.

    Args:
        x: The `rows x cols` matrix to rotate along both axes.

    Returns:
        `x` rotated by `(rows + 1) // 2` rows and `(cols + 1) // 2` columns.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _rolled2[gpu=gpu](x^, (rows + 1) // 2, (cols + 1) // 2)


def ifftshift[
    dtype: DType, n: Int, gpu: Bool = False
](var x: Static[dtype, n]) raises -> Static[dtype, n] where n > 0:
    """Undo `fftshift`: the zero-frequency bin back to index 0.
    `numpy.fft.ifftshift`.

    For even `n` the same rotation as `fftshift`; for odd `n` it is the
    other one, which is why both names exist.

    Parameters:
        dtype: The element type of `x`.
        n: The length of `x`, any `n > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.

    Args:
        x: The centered length-`n` sequence to rotate back.

    Returns:
        `x` rotated left by `n // 2`, zero frequency back at index 0.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _rolled[gpu=gpu](x^, n // 2)


def ifftshift[
    dtype: DType, rows: Int, cols: Int, gpu: Bool = False
](var x: Static[dtype, rows, cols]) raises -> Static[dtype, rows, cols] where (
    rows > 0 and cols > 0
):
    """`ifftshift` over both axes of a matrix.

    Parameters:
        dtype: The element type of `x`.
        rows: The number of rows, any `rows > 0`.
        cols: The number of columns, any `cols > 0`.
        gpu: When `True`, every kernel launches with `target="gpu"` on the
            input's device; otherwise they run on the CPU.

    Args:
        x: The centered `rows x cols` matrix to rotate back.

    Returns:
        `x` rotated by `rows // 2` rows and `cols // 2` columns.

    Raises:
        If allocating a buffer or launching a kernel on the input's device
        fails.
    """
    return _rolled2[gpu=gpu](x^, rows // 2, cols // 2)


def _freq_device[
    dtype: DType, n: Int, m: Int, kind: StaticString
](spacing: Scalar[dtype], ctx: DeviceContext) raises -> Static[dtype, m]:
    """`fftfreq` (`"full"`, `m == n`) or `rfftfreq` (`"half"`, `m == n//2
    + 1`) filled on `ctx` from each index."""
    var result = Static[dtype, m]._uninitialized(ctx)
    var dst = result.tile()
    var denominator = Scalar[dtype](n) * spacing

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var dst, var denominator}:
        var i = coord_to_index_list(coord)[0]
        var index = i
        comptime if kind == "full":
            index = i if i < (n + 1) // 2 else i - n
        dst.store[1](coord, Scalar[dtype](index) / denominator)

    elementwise[simd_width=1, target="gpu"](body, Coord(m), ctx)
    ctx.synchronize()
    return result^


def fftfreq[
    dtype: DType, n: Int
](
    spacing: Scalar[dtype] = 1,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, n] where dtype.is_floating_point():
    """The frequency grid `fft` output sits on. `numpy.fft.fftfreq`.

    `[0, 1, ..., n/2-1, -n/2, ..., -1] / (n * spacing)` -- the second half
    is negative, which is what `fftshift` reorders. On a device context
    it fills there in one launch; see `rfftfreq`.

    Parameters:
        dtype: The floating-point element type of the grid.
        n: The transform length the grid describes.

    Args:
        spacing: The sample spacing, so the grid is in cycles per unit.
        ctx: The device to build the grid on; `None` means the host.

    Returns:
        The length-`n` frequency grid in `fft` bin order.

    Raises:
        If allocating or filling the tensor on `ctx`'s device fails.
    """
    comptime if _DEVICE_FILL[dtype]:
        if ctx and ctx.value().api() != "cpu":
            return _freq_device[dtype, n, n, "full"](spacing, ctx.value())
    var values = List[Scalar[dtype]](capacity=n)
    var denominator = Scalar[dtype](n) * spacing
    for i in range(n):
        var index = i if i < (n + 1) // 2 else i - n
        values.append(Scalar[dtype](index) / denominator)
    return Static[dtype, n](
        values^,
        rebind_var[DeviceContext.Unknown](ctx.value()) if ctx else rebind_var[
            DeviceContext.Unknown
        ](DeviceContext.cpu()),
    )


def rfftfreq[
    dtype: DType, n: Int
](
    spacing: Scalar[dtype] = 1,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, n // 2 + 1] where dtype.is_floating_point():
    """The frequency grid `rfft` output sits on: `[0, 1, ..., n/2] / (n *
    spacing)`, all non-negative. `numpy.fft.rfftfreq`.

    On a device context the grid fills there, one launch over the index
    at the tensor's dtype, rather than uploading a host table; the gate is
    `numax.core.tensor`'s factories' (`_DEVICE_FILL`: not at `float64`,
    which Metal cannot compile).

    Parameters:
        dtype: The floating-point element type of the grid.
        n: The real signal length the grid describes.

    Args:
        spacing: The sample spacing, so the grid is in cycles per unit.
        ctx: The device to build the grid on; `None` means the host.

    Returns:
        The length-`n // 2 + 1` non-negative frequency grid.

    Raises:
        If allocating or filling the tensor on `ctx`'s device fails.
    """
    comptime keep = n // 2 + 1
    comptime if _DEVICE_FILL[dtype]:
        if ctx and ctx.value().api() != "cpu":
            return _freq_device[dtype, n, keep, "half"](spacing, ctx.value())
    var values = List[Scalar[dtype]](capacity=keep)
    var denominator = Scalar[dtype](n) * spacing
    for i in range(keep):
        values.append(Scalar[dtype](i) / denominator)
    return Static[dtype, keep](
        values^,
        rebind_var[DeviceContext.Unknown](ctx.value()) if ctx else rebind_var[
            DeviceContext.Unknown
        ](DeviceContext.cpu()),
    )


def fft[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], 1 << log2n]) -> Array[Complex[T], 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.fft`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the transform length `n = 2^log2n`.

    Args:
        x: The complex sequence of length `2^log2n`.

    Returns:
        The unnormalized length-`2^log2n` spectrum.
    """
    return _array_fft[T=T, log2n=log2n](x)


def fft2[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], (1 << log2n) * (1 << log2n)]) -> Array[
    Complex[T], (1 << log2n) * (1 << log2n)
]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.fft2`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of each side `n = 2^log2n`.

    Args:
        x: The `n x n` complex image, flattened row-major.

    Returns:
        The unnormalized `n x n` 2-D spectrum, flattened row-major.
    """
    return _array_fft2[T=T, log2n=log2n](x)


def fftfreq[T: FloatLike, log2n: Int](spacing: T) -> Array[T, 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.fftfreq`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the transform length `n = 2^log2n`.

    Args:
        spacing: The sample spacing, so the grid is in cycles per unit.

    Returns:
        The length-`2^log2n` frequency grid in `fft` bin order.
    """
    return _array_fftfreq[T=T, log2n=log2n](spacing)


def fftshift[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], 1 << log2n]) -> Array[Complex[T], 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.fftshift`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the transform length `n = 2^log2n`.

    Args:
        x: The complex length-`2^log2n` spectrum to rotate.

    Returns:
        `x` rotated so the zero-frequency bin sits in the middle.
    """
    return _array_fftshift[T=T, log2n=log2n](x)


def ifft[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], 1 << log2n]) -> Array[Complex[T], 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.ifft`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the transform length `n = 2^log2n`.

    Args:
        x: The complex spectrum of length `2^log2n`.

    Returns:
        The length-`2^log2n` sequence, scaled by `1/n`.
    """
    return _array_ifft[T=T, log2n=log2n](x)


def ifft2[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], (1 << log2n) * (1 << log2n)]) -> Array[
    Complex[T], (1 << log2n) * (1 << log2n)
]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.ifft2`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of each side `n = 2^log2n`.

    Args:
        x: The `n x n` complex spectrum, flattened row-major.

    Returns:
        The `n x n` image scaled by `1/n^2`, flattened row-major.
    """
    return _array_ifft2[T=T, log2n=log2n](x)


def ifftshift[
    T: FloatLike, log2n: Int
](x: Array[Complex[T], 1 << log2n]) -> Array[Complex[T], 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.ifftshift`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the transform length `n = 2^log2n`.

    Args:
        x: The centered complex length-`2^log2n` spectrum.

    Returns:
        `x` rotated so the zero-frequency bin is back at index 0.
    """
    return _array_ifftshift[T=T, log2n=log2n](x)


def irfft[
    T: FloatLike, log2n: Int
](spectrum: Array[Complex[T], (1 << log2n) // 2 + 1]) -> Array[T, 1 << log2n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.irfft`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the output length `n = 2^log2n`.

    Args:
        spectrum: The half spectrum of `2^log2n // 2 + 1` complex bins.

    Returns:
        The real length-`2^log2n` sequence whose `rfft` is `spectrum`.
    """
    return _array_irfft[T=T, log2n=log2n](spectrum)


def rfft[
    T: FloatLike, log2n: Int
](x: Array[T, 1 << log2n]) -> Array[Complex[T], (1 << log2n) // 2 + 1]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.rfft`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the input length `n = 2^log2n`.

    Args:
        x: The real sequence of length `2^log2n`.

    Returns:
        The half spectrum of `2^log2n // 2 + 1` complex bins.
    """
    return _array_rfft[T=T, log2n=log2n](x)


def rfftfreq[
    T: FloatLike, log2n: Int
](spacing: T) -> Array[T, (1 << log2n) // 2 + 1]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.fft._array.fft.rfftfreq`.

    Parameters:
        T: The `FloatLike` conformer of each element.
        log2n: The base-2 logarithm of the real signal length `n = 2^log2n`.

    Args:
        spacing: The sample spacing, so the grid is in cycles per unit.

    Returns:
        The length-`2^log2n // 2 + 1` non-negative frequency grid.
    """
    return _array_rfftfreq[T=T, log2n=log2n](spacing)
