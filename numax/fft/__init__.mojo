"""`numax.fft`: discrete Fourier transforms.

```mojo
from numax.fft import fft, ifft, rfft, irfft, fft2, fftn, fftfreq, fftshift
```

Radix-2 and radix-4 Cooley-Tukey at a power of two, Bluestein's chirp-z at
every other length over `Tensor`. MAX ships **no forward transform at all** -- its only one is `nn.irfft`, inverse-only,
last-axis-only and NVIDIA-only over the private `_cufft` -- so this is an
**extend** rather than a delegation, written in MAX's idiom with `gpu: Bool`
selecting the target and the data device-resident between launches. The
first six stages and the bit-reversal gather run together in registers, and
every pair of stages after them is one radix-4 launch, so a `2^17`-point
transform is 7 kernels rather than 18.

Two tiers under one import. A name the two tiers share is one function
with two overloads, picked by the argument -- a `Tensor` takes the device
tier, an `Array[T, n]` of `FloatLike` values the register tier -- and the
register tier's own names are exported here too:

| Tier | Holds | Good for |
| --- | --- | --- |
| `Tensor`, `SIMD`-only, tier 2 | the large transform: `1 + ceil((log2(n) - 6) / 2)` device launches, no host round trip; also the only tier with `dct`/`dst` |
| `Array[Complex[T], n]`, `FloatLike`-generic, tier 1 | the small one: register-resident, differentiates at `Dual`, runs per SIMD lane inside a kernel body |

The `Tensor` tier carries `fft`/`ifft`,
`rfft`/`irfft`, `fft2`/`ifft2`/`rfft2`/`irfft2` (rectangular, where the
`Array` tier's is square), `fftn`/`ifftn` at any rank and `rfftn`/`irfftn`
at ranks 1 to 3, the Hermitian pair `hfft`/`ihfft`, each under NumPy's
three `norm` modes, `fftshift`/`ifftshift` at rank 1 and 2,
`fftfreq`/`rfftfreq`, `next_fast_len` -- the next power of two, the length
this engine is fast at -- and the `Spectrum` pair they travel in; and, from
`numax.fft.trig`, the real trigonometric transforms `dct`/`idct` and
`dst`/`idst`, types I-IV under SciPy's three norms, each one complex DFT,
and their every-axis forms `dctn`/`idctn`/`dstn`/`idstn`.
`circular_convolve` is `Array`-tier only; over `Tensor` the same identity is
`numax.signal`'s to spell.
"""

from .fft import (
    Spectrum,
    fft,
    fft2,
    fftfreq,
    fftn,
    fftshift,
    hfft,
    ifft,
    ifft2,
    ifftn,
    ifftshift,
    ihfft,
    irfft,
    irfft2,
    irfftn,
    next_fast_len,
    rfft,
    rfft2,
    rfftfreq,
    rfftn,
)
from .trig import dct, dctn, dst, dstn, idct, idctn, idst, idstn
from ._array import (
    circular_convolve,
)
