"""The trait every numeric kernel in `numax` is written against.

**This module defines tier 1.** `FloatLike` is the trait a tier-1 kernel is
written against, and the branchless selection helpers here (`max_of`,
`min_of`, `ge_indicator`, `blend`) are how such a kernel picks between two
values per lane without branching. `docs/architecture.md`'s "Two tiers" has
the boundary; every module in numax declares which side it is on.

A kernel bounded on `FloatLike` names no SIMD width, no dtype, and no
instruction set -- only the handful of operations it actually needs. Floating-
point `SIMD[dtype, width]` (including `Float64`, `Float32`, `Float16`,
`BFloat16`, and vectors thereof) conforms to `FloatLike` directly via Mojo
1.3's retroactive `__extension SIMD(FloatLike)` below, so callers pass plain
scalars and SIMD vectors straight into any tier-1 kernel with zero wrapper
types. Swap the type to `Dual`, `Gradient`, `Compensated`, `Decimal`,
`Complex`, or `Interval` to differentiate, widen precision, or enclose ranges
through the exact same kernel.

The trait is intentionally small: enough to build the `special` module's
activations and any similar closed-form kernel on it, and no more. Add an
operation here only when a kernel genuinely needs it -- every method added
is one more thing every future `FloatLike` type must implement.
"""

from std.math import (
    ceil as _ceil,
    copysign as _copysign,
    cos as _cos,
    erfc as _erfc,
    floor as _floor,
    sin as _sin,
    sqrt as _sqrt,
    trunc as _trunc,
)

from .libm import erf as _erf, exp as _exp, log as _log


trait FloatLikeBase(Copyable, Deinitable):
    """The minimal arithmetic a real-valued vectorized kernel needs."""

    @staticmethod
    def one() -> Self:
        """The multiplicative identity, at whatever width/precision `Self` is.

        Returns:
            `1` in every lane, with any auxiliary component (derivative, error
            term) zero.
        """
        ...

    def __add__(self, rhs: Self) -> Self:
        """The sum `self + rhs`, lane-wise.

        Args:
            rhs: The addend.

        Returns:
            `self + rhs`, carrying whatever extra components `Self` tracks.
        """
        ...

    def __mul__(self, rhs: Self) -> Self:
        """The product `self * rhs`, lane-wise.

        Args:
            rhs: The multiplier.

        Returns:
            `self * rhs`, carrying whatever extra components `Self` tracks.
        """
        ...

    def __neg__(self) -> Self:
        """The negation `-self`, lane-wise.

        Returns:
            `-self`, exact at every conformer in numax.
        """
        ...

    def __sub__(self, rhs: Self) -> Self:
        """`self - rhs`.

        The one method here with a body rather than `...`: it is exactly
        `self + (-rhs)`, so no conformer implements it and adding it did not
        pay the usual "every present and future conformer must implement
        this" cost. It buys back the 191 call sites that used to spell
        subtraction the long way -- including `Interval.width`, whose
        docstring said `hi - lo` while its body could not.

        A conformer that can subtract more accurately than it can negate and
        add is free to override; none of the ones here can, since negation is
        exact at every one of them.

        Args:
            rhs: The subtrahend.

        Returns:
            `self + (-rhs)`.
        """
        return self + (-rhs)

    def __truediv__(self, rhs: Self) -> Self:
        """The quotient `self / rhs`, lane-wise.

        Args:
            rhs: The divisor.

        Returns:
            `self / rhs`; a zero divisor gives whatever the conformer's
            arithmetic produces.
        """
        ...

    def exp(self) -> Self:
        """The exponential `e^self`, lane-wise.

        Returns:
            `e^self` at the conformer's precision.
        """
        ...

    def ln(self) -> Self:
        """The natural logarithm. Only meaningful for `self > 0`.

        Returns:
            `ln(self)` at the conformer's precision.
        """
        ...

    def sqrt(self) -> Self:
        """The square root. Only meaningful for `self >= 0`.

        Held out of the trait for a long time on the "one call site isn't
        reason enough" rule -- `numax.special.bessel`'s `_inv_sqrt` and
        `numax.special.lambertw`'s branch-point seed each spelled it
        `exp(0.5 * ln(x))` instead. Two things changed: the call sites
        multiplied (Cholesky, complex modulus, distribution normalizers,
        interval bounds, FFT magnitudes), and the workaround turned out to
        be genuinely worse rather than merely verbose. `exp(0.5*ln(x))`
        costs two transcendental calls where hardware has a single `sqrt`
        instruction, and it loses accuracy doing it, since the `ln` result's
        rounding error gets amplified back through `exp`.

        Returns:
            The non-negative square root of `self`.
        """
        ...

    def erf(self) -> Self:
        """The error function, `(2/sqrt(pi)) * integral(exp(-t^2), 0, self)`.

        Returns:
            `erf(self)` at the conformer's precision.
        """
        ...

    def erfc(self) -> Self:
        """The complementary error function, `1 - erf(self)`.

        A trait method rather than `Self.one() - self.erf()` uniformly:
        that expression cancels catastrophically for large `self` (`erf`
        is already within rounding distance of `1` there), which is
        exactly the case a conformer with a real `erfc` -- `Plain`, via
        `std.math.erfc` -- exists to avoid. See `default_erf_approx`
        below for the conformers using it as their `erfc`, too.

        Returns:
            `1 - erf(self)`, without the cancellation where the conformer
            allows.
        """
        ...

    def sin(self) -> Self:
        """The sine of `self` in radians, lane-wise.

        Returns:
            `sin(self)` at the conformer's precision.
        """
        ...

    def cos(self) -> Self:
        """The cosine of `self` in radians, lane-wise.

        Returns:
            `cos(self)` at the conformer's precision.
        """
        ...

    @staticmethod
    def constant(v: Float64) -> Self:
        """Build a literal coefficient as `Self`.

        Lets a kernel embed constants (polynomial coefficients, etc.)
        without knowing how `Self` represents a value -- `Dual` gives the
        constant a zero derivative, `Compensated` gets to decide how much
        of `v` survives the trip through a single `dtype` lane.

        Args:
            v: The literal value to embed.

        Returns:
            `v` represented as `Self`, with any auxiliary component zero.
        """
        ...

    def abs(self) -> Self:
        """The absolute value `|self|`, lane-wise.

        Returns:
            `|self|`, with any auxiliary component following the conformer's
            rule.
        """
        ...

    def copysign(self, sign_source: Self) -> Self:
        """Return `self`'s magnitude with `sign_source`'s sign.

        Lets a kernel derived for `x >= 0` extend to all `x` via
        `result.copysign(x)`, without ever branching on `Self` itself --
        which may hold a SIMD vector with mixed-sign lanes.

        Args:
            sign_source: The value whose sign, lane by lane, is copied onto
                `self`.

        Returns:
            `|self|` carrying `sign_source`'s sign; a zero `sign_source` counts
            as positive.
        """
        ...

    def floor(self) -> Self:
        """The largest integer value `<= self`, as a `Self`.

        Held out of the trait for a long time on the same "one call site
        isn't reason enough" rule that delayed `sqrt` -- until
        `numax.core.interval`'s `sin`/`cos` needed it for real: a tight
        enclosure has to know whether an input interval contains a peak or
        trough, which is a `floor` of a scaled argument (see
        `numax/core/interval.mojo`'s own docstring). That's a genuine kernel
        that needed a genuinely new capability, the same bar `sqrt`'s
        promotion was held to.

        Returns:
            `self` rounded toward negative infinity.
        """
        ...

    def ceil(self) -> Self:
        """The smallest integer value `>= self`, as a `Self`.

        Added alongside `floor` for the same kernel (`numax.core.interval`'s
        tight `sin`/`cos` enclosure needs both directions of rounding, one
        per bound of the interval it's enclosing).

        Returns:
            `self` rounded toward positive infinity.
        """
        ...

    def trunc(self) -> Self:
        """`self` rounded toward zero, as a `Self`.

        The third of the pair, added for the same kernel:
        `numax.core.interval`'s peak/trough detection composes `floor`/`ceil`
        of a *shifted* argument, but the branchless index computation
        underneath (turning "does this interval contain a peak" into an
        arithmetic comparison of two rounded quantities) is most directly
        expressed with a round-toward-zero, which `floor`/`ceil` alone
        don't give without an extra sign check.

        Returns:
            `self` rounded toward zero.
        """
        ...


# Retroactive `FloatLike` conformance for floating-point `SIMD` scalars
# and vectors: `exp`, `ln`, and `erf` route through `numax.core.libm`
# (fdlibm in SIMD form, within 1 ulp at `float64`); remaining transcendentals
# delegate to `std.math`; arithmetic operators are inherited from `SIMD`.
__extension SIMD(FloatLikeBase):
    @staticmethod
    @always_inline
    def one() -> Self:
        return Self(1)

    @staticmethod
    @always_inline
    def constant(v: Float64) -> Self:
        return Self(v)

    @always_inline
    def exp(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _exp(self)
        else:
            comptime assert (
                False
            ), "FloatLike.exp requires a floating-point SIMD dtype"

    @always_inline
    def ln(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _log(self)
        else:
            comptime assert (
                False
            ), "FloatLike.ln requires a floating-point SIMD dtype"

    @always_inline
    def sqrt(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _sqrt(self)
        else:
            comptime assert (
                False
            ), "FloatLike.sqrt requires a floating-point SIMD dtype"

    @always_inline
    def erf(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _erf(self)
        else:
            comptime assert (
                False
            ), "FloatLike.erf requires a floating-point SIMD dtype"

    @always_inline
    def erfc(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _erfc(self)
        else:
            comptime assert (
                False
            ), "FloatLike.erfc requires a floating-point SIMD dtype"

    @always_inline
    def sin(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _sin(self)
        else:
            comptime assert (
                False
            ), "FloatLike.sin requires a floating-point SIMD dtype"

    @always_inline
    def cos(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _cos(self)
        else:
            comptime assert (
                False
            ), "FloatLike.cos requires a floating-point SIMD dtype"

    @always_inline
    def abs(self) -> Self:
        return self.__abs__()

    @always_inline
    def copysign(self, sign_source: Self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _copysign(self, sign_source)
        else:
            comptime assert (
                False
            ), "FloatLike.copysign requires a floating-point SIMD dtype"

    @always_inline
    def floor(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _floor(self)
        else:
            comptime assert (
                False
            ), "FloatLike.floor requires a floating-point SIMD dtype"

    @always_inline
    def ceil(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _ceil(self)
        else:
            comptime assert (
                False
            ), "FloatLike.ceil requires a floating-point SIMD dtype"

    @always_inline
    def trunc(self) -> Self:
        comptime if Self.dtype.is_floating_point():
            return _trunc(self)
        else:
            comptime assert (
                False
            ), "FloatLike.trunc requires a floating-point SIMD dtype"


def _simd_is_floatlike[T: FloatLikeBase](x: T) -> Bool:
    return True


comptime FloatLike = FloatLikeBase if _simd_is_floatlike(
    Float64()
) else FloatLikeBase
"""The bound every kernel is written against: `FloatLikeBase`, whose
docstring lists the operations.

Both arms are the same trait. Mojo 1.3 looks an `__extension` up lazily: a
call `f(x)` with `x: Float64`, compiled in any module but `main`, reports
that `Float64` does not conform unless something has already asked. Naming
the bound through this condition asks, so every use of `FloatLike` does,
and no caller has to import or call anything first.
"""


def max_of[T: FloatLike](a: T, b: T) -> T:
    """The larger of `a` and `b`, lane-wise and branchless, as an exact
    selection: the sign of `a - b` (read off through `copysign`) picks one
    operand and the result *is* that operand, bit for bit.

    Lives here, next to the trait, rather than in any one kernel: clamping
    an argument into a function's valid domain before it reaches `ln` (so
    that *both* sides of a blend are safe to evaluate everywhere) is the
    single most common thing every kernel in `numax` does, and it
    shouldn't be re-derived per module.

    It used to be the identity `(a + b + |a - b|) / 2`, which is a maximum
    only when `a + b` and `a - b` both hold the smaller operand exactly:
    `min_of(1e-9, 2)` came out as `1.00000008e-9` (the `2 +- 1e-9` sums
    keep sixteen digits of `2`, seven of the `1e-9`), `min_of(1e-30, 2)`
    as exactly `0`, and `max_of(-1, 1e-30)` as `0` -- and every tier-1
    kernel that clamps a small argument before a blend inherited the loss:
    `sici(1e-9)` read `1.00000008e-9`. The selection form has none of
    that, at the price of one `copysign` more.

    Where `a == b` the `>=` side wins, so `max_of(x, x)` is `x`; a NaN in
    either operand propagates, as it did before.

    Parameters:
        T: The `FloatLike` conformer both operands share.

    Args:
        a: The first operand, returned where `a >= b`.
        b: The second operand, returned where `a < b`.

    Returns:
        The lane-wise maximum, bit-identical to the operand it selects.
    """
    var take_a = ge_indicator(a, b)
    return a * take_a + b * (T.one() - take_a)


def min_of[T: FloatLike](a: T, b: T) -> T:
    """The smaller of `a` and `b`, lane-wise and branchless -- `max_of`'s
    exact selection with the indicator flipped: `a` where `a <= b`, else
    `b`.

    Parameters:
        T: The `FloatLike` conformer both operands share.

    Args:
        a: The first operand, returned where `a <= b`.
        b: The second operand, returned where `a > b`.

    Returns:
        The lane-wise minimum, bit-identical to the operand it selects.
    """
    var take_a = ge_indicator(b, a)
    return a * take_a + b * (T.one() - take_a)


def ge_indicator[T: FloatLike](x: T, threshold: T) -> T:
    """`1` where `x >= threshold`, `0` where `x < threshold` -- branchless.

    Reads the sign of `x - threshold` off via `copysign` (`+1`/`-1`) rather
    than a comparison, then remaps `{-1, +1}` to `{0, 1}`. `copysign`'s
    `+1`-at-exactly-zero convention puts the `x == threshold` boundary on
    the `>=` side.

    This is the primitive that stands in for a per-lane branch throughout
    `numax`: a `Self` may hold a SIMD vector whose lanes disagree about
    which side of `threshold` they're on, and an ordinary `if` would branch
    on the whole vector. Pair it with `blend` below.

    Parameters:
        T: The `FloatLike` conformer both operands share.

    Args:
        x: The value compared against `threshold`.
        threshold: The boundary; `x == threshold` maps to `1`.

    Returns:
        `1` in lanes where `x >= threshold` and `0` elsewhere, as a `T`.
    """
    var sign = T.one().copysign(x - threshold)
    return (sign + T.one()) / T.constant(2.0)


def guard_nonzero[T: FloatLike](x: T, floor: T) -> T:
    """`x` with its magnitude raised to at least `floor`, sign preserved.

    The branchless form of "if this denominator has landed on zero, nudge
    it" -- Lentz's continued-fraction guard in `numax.special.beta`, and the
    zero-derivative guard in `numax.optimize`. `copysign`'s `+1`-at-zero
    convention means an exactly-zero `x` comes back as `+floor`.

    Parameters:
        T: The `FloatLike` conformer both operands share.

    Args:
        x: The value to guard, typically a denominator.
        floor: The smallest magnitude allowed through; should be positive.

    Returns:
        `max(|x|, floor)` with `x`'s sign, `+floor` where `x` is exactly zero.
    """
    return max_of(x.abs(), floor).copysign(x)


def blend[T: FloatLike](indicator: T, if_one: T, if_zero: T) -> T:
    """Pick `if_one` where `indicator` is `1` and `if_zero` where it's `0`.

    The arithmetic stand-in for a per-lane `select`. Both arguments are
    always evaluated by the caller before they get here, so both must be
    numerically valid over the whole domain -- multiplying a NaN by a `0`
    indicator yields NaN, not zero. Clamping the "wrong" side's argument
    into a safe range with `max_of`/`min_of` first is how the kernels here
    guarantee that.

    Parameters:
        T: The `FloatLike` conformer all three operands share.

    Args:
        indicator: A `0`/`1` selector per lane, as `ge_indicator` produces.
        if_one: The value taken in lanes where `indicator` is `1`.
        if_zero: The value taken in lanes where `indicator` is `0`.

    Returns:
        `if_one * indicator + if_zero * (1 - indicator)`.
    """
    return if_one * indicator + if_zero * (T.one() - indicator)


def default_erf_approx[T: FloatLike](x: T) -> T:
    """Abramowitz & Stegun 7.1.26's rational approximation of `erf`.

    The shared fallback for `FloatLike.erf()` on conformers with no faster
    or more precise native source -- `Compensated` and `Decimal` both call
    this directly as their own `erf()`. Lives here, next to the trait,
    rather than in `numax.special.erf`, so those base numeric types don't have to
    depend on a special-function module built on top of `FloatLike` --
    `Plain.erf()` skips this entirely in favor of `std.math.erf` (which is
    GPU-compatible and doesn't share this approximation's cancellation
    error near `x = 0`; see `tests/core/test_compensated.mojo`), and `Dual.erf()`
    skips it via the chain rule over its `Inner`'s own `erf()`.

    Max absolute error ~1.5e-7 for `x >= 0`, extended to negative `x` via
    `copysign` since `erf` is odd -- the formula itself is only derived for
    `x >= 0`.

    Parameters:
        T: The `FloatLike` conformer to evaluate the approximation in.

    Args:
        x: The argument, any sign.

    Returns:
        `erf(x)` to an absolute error of about `1.5e-7`.
    """
    var ax = x.abs()

    var t = T.one() / (T.one() + T.constant(0.3275911) * ax)

    # Horner's method: ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t.
    var poly = (
        (
            (
                (T.constant(1.061405429) * t + T.constant(-1.453152027)) * t
                + T.constant(1.421413741)
            )
            * t
            + T.constant(-0.284496736)
        )
        * t
        + T.constant(0.254829592)
    ) * t

    var erf_ax = T.one() - (poly * (-(ax * ax)).exp())
    return erf_ax.copysign(x)
