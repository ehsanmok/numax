---
title: FFTs and signal processing
section: Use-Case Guides
order: 4
summary: Arbitrary-length 1-D/2-D/N-D FFTs with ComplexTensor, DCT/DST, FIR and IIR filter design, zero-phase filtering, spectral estimation, and peak detection with full examples.
---

# FFTs and signal processing

`numax.fft` provides arbitrary-length discrete Fourier and trigonometric transforms over `Tensor` and `ComplexTensor` on CPU and GPU. `numax.signal` builds convolution, filter design, time-domain filtering, spectral estimation, and peak detection on top of it.

## Discrete Fourier and trig transforms (`numax.fft`)

`numax.fft` handles any transform length $n$ on `Tensor` and `ComplexTensor`:

- Power-of-two lengths: SIMD radix-4 and radix-2 on CPU; single-CTA shared-memory GPU kernels up to $n = 4096$ and fused multi-stage device launches beyond.
- Arbitrary lengths: Bluestein's chirp-z transform reduces any $n$ to a fast power-of-two convolution. Call `next_fast_len(n)` when you can zero-pad to a fast length.
- Real and Hermitian transforms: `rfft`, `irfft`, `hfft`, `ihfft` exploit conjugate symmetry to cut work and storage roughly in half.
- Multidimensional transforms: `fft2`, `ifft2`, `rfft2`, `irfft2`, `fftn`, `ifftn`, `rfftn`, `irfftn` transform one axis at a time while staying device-resident between axes.
- Cosine and sine transforms: `dct`, `idct`, `dst`, `idst`, `dctn`, `dstn` for Types I through IV.
- Frequency grids and shifting: `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`.
- Differentiable `Array` tier: power-of-two `fft` over `Array[Complex[T], n]` accepts `Dual` for spectral sensitivities.

`ComplexTensor` (`StaticComplex`, `DynamicComplex`) stores real and imaginary parts as a structure-of-arrays (`re`, `im`) pair of `Tensor`s. It supports full complex arithmetic, `@`, `vdot`, and `complex_from_polar`.

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import Static, linspace
from numax.fft import irfft, next_fast_len, rfft, rfftfreq

def main() raises:
    var ctx = DeviceContext.cpu()
    var x = linspace[16, DType.float64](0.0, 1.0, ctx=ctx)

    var spec = rfft(x^)                 # 9 complex frequency bins (n // 2 + 1)
    var freqs = rfftfreq[DType.float64, 16](1.0 / 16.0, ctx)
    var dc = spec[0].to_host()[0]       # a `Spectrum` is a (real, imag) pair
    var rebuilt = irfft[n=16](spec^)    # recovers x to machine precision
    print("next fast len >= 1000:", next_fast_len(1000))
    print("DC bin:", dc, "first freq:", freqs.to_host()[1])
    print("rebuilt[0]:", rebuilt.to_host()[0])
```

## Convolution, filtering, and three shapes of work

![Signal processing filter pipeline](../diagrams/signal-pipeline.excalidraw.svg)

Work in `numax.signal` has three algorithmic shapes, and νMAX runs each on the hardware path that fits it:

1. Per-output independent launches (CPU & GPU): `convolve`, `correlate`, `convolve2d`, `correlate2d`, `medfilt`, `savgol_filter`, `detrend`, `resample`, `resample_poly`, `upfirdn`, and window generators (`hann`, `hamming`, `blackman`, `bartlett`, `kaiser`, `tukey`, `chebwin`, `flattop`, `nuttall`, `boxcar`, `get_window`). Every output sample is independent, so they launch unchanged on CPU or GPU.
2. FFT-backed batched transforms (CPU & GPU): `fftconvolve`, `periodogram`, `welch`, `stft`, and `spectrogram`. Use direct `convolve` for short kernels and `fftconvolve` for long kernels where $O(n \log n)$ beats $O(n k)$ (see [Performance](../performance.md) for measured crossover lengths).
3. Sequential IIR/FIR recurrences (host `float64`): `lfilter` (`lfilter_zi`, `lfiltic`), `filtfilt`, `sosfilt` (`sosfilt_zi`), `sosfiltfilt`, and `deconvolve`. Sample $k$ depends on sample $k - 1$, so they execute on the host by design.

### Filter design and analysis

- FIR: `firwin` designs linear-phase lowpass, highpass, bandpass, and bandstop filters using any window.
- IIR: `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirfilter`, `iirnotch`, `iirpeak`, plus order estimators `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`.
- Representations and analysis: designs come out as `OUTPUT_BA` (`TransferFunction`), `OUTPUT_ZPK` (`ZerosPolesGain`), or `OUTPUT_SOS` (second-order sections, recommended for high-order filters to avoid coefficient sensitivity). Convert with `tf2sos`, `sos2tf`, `tf2zpk`, `zpk2sos`, `bilinear`, and evaluate responses with `freqz`, `sosfreqz`, and `group_delay`.

## End-to-end two-tone signal processing pipeline

**Source:** [`examples/intermediate/signal_processing.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/signal_processing.mojo)
**Run:** `pixi run example-signal-processing`

One 1,024-sample recording sampled at $f_s = 1000\text{ Hz}$ (a 50 Hz tone plus a 220 Hz tone at one-third amplitude on top of slow drift and jitter) goes through the whole `numax.signal` pipeline. The example generates a window, designs an FIR filter (`firwin`), and checks that direct `convolve` and `fftconvolve` match to machine precision. It then applies a causal `lfilter`, designs a 4th-order Butterworth IIR filter (`butter`), evaluates it with `freqz`, and runs it zero-phase with `filtfilt`. It also runs the nonlinear `medfilt` and `savgol_filter`, and recovers both tones with a `welch` PSD and `find_peaks`:

```mojo
from std.math import sin
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.signal import (
    MODE_VALID, butter, convolve, fftconvolve, filtfilt, find_peaks,
    firwin, freqz, get_window, lfilter, medfilt, savgol_filter, welch,
)

comptime dtype = DType.float64
comptime n = 1024
comptime fs = 1000.0
comptime taps = 33


def two_tones(ctx: DeviceContext.Optional) raises -> Static[dtype, n]:
    """50 Hz + 0.33 * 220 Hz on a slow drift with deterministic jitter."""
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        var t = Float64(i) / fs
        var h = (i * 2654435761 + 12345) % 16777216
        var jitter = 0.05 * (Float64(h) / 16777216.0 - 0.5)
        values.append(
            Scalar[dtype](
                sin(2.0 * 3.141592653589793 * 50.0 * t)
                + 0.33 * sin(2.0 * 3.141592653589793 * 220.0 * t)
                + 0.4 * t
                + jitter
            )
        )
    return Static[dtype, n](values^, ctx)


def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Periodic Hann window (fftbins=True for spectral transforms)
    var win = get_window[dtype=dtype, n=8]("hann", fftbins=True, ctx=ctx)
    print("hann(8):", win)

    # 2. 33-tap FIR lowpass at 0.2 * Nyquist (100 Hz): passes 50 Hz, blocks 220 Hz
    var direct = convolve[mode=MODE_VALID](
        two_tones(ctx), firwin[dtype=dtype, numtaps=taps]([0.2], ctx=ctx)
    )
    var via_fft = fftconvolve[mode=MODE_VALID](
        two_tones(ctx), firwin[dtype=dtype, numtaps=taps]([0.2], ctx=ctx)
    )
    var d = direct.to_host()
    var t = via_fft.to_host()
    var worst = Float64(0)
    for i in range(n - taps + 1):
        worst = max(worst, abs(Float64(d[i]) - Float64(t[i])))
    print("max |convolve - fftconvolve| =", worst)

    # 3. Causal recurrence lfilter with a = [1]
    var unity = Static[dtype, 1]([Scalar[dtype](1)], ctx)
    var fir_out = lfilter(firwin[dtype=dtype, numtaps=taps]([0.2], ctx=ctx), unity, two_tones(ctx))
    print("lfilter[512] =", fir_out.to_host()[512])

    # 4. 4th-order Butterworth IIR design, frequency response, and zero-phase filtfilt
    var design = butter[dtype=dtype, order=4](0.1, ctx=ctx)
    var resp = freqz[worN=8](
        Static[dtype, 5](design.b.to_host(), ctx),
        Static[dtype, 5](design.a.to_host(), ctx),
    )
    var re = resp.real.to_host()
    var im = resp.imag.to_host()
    print("|H| at DC =", (Float64(re[0]) ** 2 + Float64(im[0]) ** 2) ** 0.5)
    print("|H| near Nyquist =", (Float64(re[7]) ** 2 + Float64(im[7]) ** 2) ** 0.5)

    var zero_phase = filtfilt(
        Static[dtype, 5](design.b.to_host(), ctx),
        Static[dtype, 5](design.a.to_host(), ctx),
        two_tones(ctx),
    )
    print("filtfilt[512] =", zero_phase.to_host()[512])

    # 5. Nonlinear median filter and Savitzky-Golay cubic polynomial smoother
    print("medfilt(5)[512]        =", medfilt[kernel_size=5](two_tones(ctx)).to_host()[512])
    print("savgol_filter(11,3)[512] =", savgol_filter[window_length=11, polyorder=3](two_tones(ctx)).to_host()[512])

    # 6. Welch PSD (7 half-overlapping 256-sample frames) + find_peaks recovering 50 Hz and 220 Hz
    var est = welch[nperseg=256](two_tones(ctx), fs=fs)
    var freqs = est.frequencies.to_host()
    var located = find_peaks(Static[dtype, 129](est.power.to_host(), ctx), height=0.001)
    print("Detected spectral peaks:")
    for i in range(located.size()):
        print(" ", freqs[Int(located[i])], "Hz")
```

## Spectral estimation, analytic signals, and qualified names

| Task | Function | Notes |
|---|---|---|
| Power spectral density | `periodogram`, `welch` | Welch averages overlapping windowed segments via batched FFTs |
| Time-frequency analysis | `stft`, `spectrogram` | Framed transforms with configurable window and overlap |
| Analytic signal and envelope | `numax.signal.hilbert` | Qualified import because flat `numax.hilbert` is the Hilbert matrix in `numax.linalg` |
| Peak detection and widths | `find_peaks`, `find_peaks_cwt`, `peak_widths`, `argrelmax`, `argrelmin`, `argrelextrema` | Supports height, threshold, distance, and prominence filtering |
| Test waveforms | `chirp`, `sawtooth`, `numax.signal.square` | Qualified `numax.signal.square` avoids colliding with elementwise $x^2$ |
