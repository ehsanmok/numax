---
title: "6. Signals, statistics and files"
section: Tutorial
order: 6
summary: Transform and filter a signal, draw random samples, test hypotheses, and exchange arrays with NumPy.
---

# Signals, statistics and files

## Fourier transforms

A real signal of length $n$ has $n/2 + 1$ distinct frequencies, and `rfft` returns those. Its result is a pair of tensors, real and imaginary.

```mojo
from std.math import pi, sin
from numax.prelude import *
from numax.stats import argmax


def main() raises:
    comptime n = 256
    var x = zeros[f64, n]()
    for i in range(n):
        x[i] = sin(2.0 * pi * 20.0 * Float64(i) / n)

    var spectrum = rfft(copy(x))
    var power = spectrum[0] * spectrum[0] + spectrum[1] * spectrum[1]
    print("strongest bin:", argmax(power))

    var back = irfft[n=n](spectrum^)
    print("round trip:", allclose(back, x, atol=1e-12))
```

```text
strongest bin: 20
round trip: True
```

`rfft` and `irfft` reuse their argument's memory, which is why the first call gets a `copy` and the second gives its spectrum up with `^`.

Any length works. Powers of two are fastest, and `next_fast_len` suggests a length to pad to. `ComplexTensor` with `fft` and `ifft` covers complex input.

## Filtering and finding peaks

This signal has tones at 50 Hz and 220 Hz. A low-pass filter removes the higher one, and a Welch estimate shows it.

```mojo
from std.math import pi, sin
from numax.prelude import *
from numax.signal import butter, filtfilt, find_peaks, welch


def peaks(x: Static[f64, 1024]) raises:
    var spectrum = welch[nperseg=256](x, fs=1000.0)
    var power = Static[f64, 129](spectrum.power.to_host())
    var found = find_peaks(power, height=0.0005)
    for i in range(found.size()):
        print("   ", spectrum.frequencies[Int(found[i])], "Hz")


def main() raises:
    var x = zeros[f64, 1024]()
    for i in range(1024):
        var t = 2.0 * pi * Float64(i) / 1000.0
        x[i] = sin(50.0 * t) + 0.3 * sin(220.0 * t)

    print("before:")
    peaks(x)

    # Order 4, cutoff at 0.2 of Nyquist: 100 Hz.
    var design = butter[dtype=f64, order=4](0.2)
    print("after:")
    peaks(filtfilt(design.b, design.a, x))
```

```text
before:
    50.78125 Hz
    218.75 Hz
after:
    50.78125 Hz
```

The peaks land on bins of 3.9 Hz, the resolution of a 256-sample window at 1 kHz. `filtfilt` runs the filter in both directions, which cancels its delay. Use `lfilter` when the data arrives live. `stft` and `istft` track a spectrum over time.

![From a filter specification to a filtered signal and its spectrum](../diagrams/signal-pipeline.excalidraw.svg)

The program above follows the top row: `butter` designs, `filtfilt` applies and `welch` shows the result. The lower path covers cleanup that needs no filter design.

## Random numbers and distributions

A `Generator` is seeded explicitly, and the same seed gives the same uniform draws on the CPU and the GPU.

```mojo
from numax.prelude import *
from numax.stats import Generator, norm, quantile, stddev, ttest_ind


def main() raises:
    var rng = Generator(seed=7)
    var control = rng.normal[f64, 500]()
    var treated = rng.normal[f64, 500]() + 0.3

    print("mean:", mean(control), " sd:", stddev(control))
    print("median:", quantile(control, 0.5))

    var test = ttest_ind(control, treated)
    print("t =", test.statistic, " p =", test.pvalue)

    # Each distribution is a namespace: pdf, cdf, sf, ppf, ...
    print("97.5% point:", norm.ppf(0.975, 0.0, 1.0))
    var z = Static[f64, 3]([-1.0, 0.0, 1.0])
    print("cdf:", norm.cdf(z, 0.0, 1.0))
```

```text
mean: -0.003906938108637037  sd: 0.9591927311386755
median: 0.004489938589283801
t = -3.827107312102928  p = 0.0001377229982656436
97.5% point: 1.959963984540054
cdf: [0.1587, 0.5, 0.8413]
```

## A smooth density

`gaussian_kde` estimates a density from samples, using Scott's rule for the bandwidth unless told otherwise.

```mojo
from numax.prelude import *
from numax.stats import Generator, gaussian_kde


def main() raises:
    var rng = Generator(seed=7)
    var sample = rng.normal[f64, 2000]()
    var density = gaussian_kde[f64].create(sample)

    var at = Static[f64, 3]([-1.0, 0.0, 1.0])
    print("estimated:", density.evaluate(at))
    print("exact:     [0.2420, 0.3989, 0.2420]")
```

```text
estimated: [0.2249, 0.4108, 0.2419]
exact:     [0.2420, 0.3989, 0.2420]
```

## Files

νMAX reads and writes NumPy's formats itself, without Python. `.npy` holds one array and `.npz` several.

```mojo
from numax.io import loadz, numpy, savez
from numax.prelude import *


def main() raises:
    var weights = linspace[6, f32](0.0, 1.0)
    numpy.save(weights, "/tmp/numax_tutorial.npy")
    var back = numpy.load[f32, 6]("/tmp/numax_tutorial.npy")
    print("same:", array_equal(weights, back))

    var labels = Static[i32, 3]([1, 2, 3])
    savez("/tmp/numax_tutorial.npz", "weights", weights, "labels", labels)
    var archive = loadz("/tmp/numax_tutorial.npz")
    print("labels:", archive.get[i32, 3]("labels"))

    # The type you ask for is checked against the file.
    try:
        _ = numpy.load[f64, 6]("/tmp/numax_tutorial.npy")
    except e:
        print("refused:", e)
```

```text
same: True
labels: [1, 2, 3]
refused: numax.io.numpy.load: dtype mismatch -- the file holds '<f4' but '<f8' was requested
```

`np.load` opens both files. For CSV and other delimited text, use `loadtxt` and `savetxt`.

## Where to go from here

- The [examples gallery](../examples/index.md) has 30 longer programs.
- The use-case guides, starting with [linear algebra](../guides/linear-algebra.md), compare the options within each area.
- [Coming from NumPy and SciPy](../coming-from-numpy-scipy.md) maps names you know to names here.
