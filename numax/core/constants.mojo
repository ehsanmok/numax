"""Mathematical constants, at `Float64` and at any `FloatLike`.

**This module is tier 1.** Two constants and their `FloatLike` lifts.

`pi` and `e` only. Physical constants are deliberately absent: a numerics
library is not a units library, and a caller who needs the speed of light
needs a whole table with units attached rather than one value without.

The `_at` forms exist because `T.constant(...)` is how a `FloatLike` kernel
names a literal, and writing `T.constant(3.141592653589793)` inline loses
the name at the call site.
"""

from .numeric import FloatLike, _SIMD_FLOATLIKE_READY

comptime pi: Float64 = 3.141592653589793
"""Ratio of a circle's circumference to its diameter."""

comptime e: Float64 = 2.718281828459045
"""Base of the natural logarithm."""


def pi_at[T: FloatLike]() -> T where _SIMD_FLOATLIKE_READY or True:
    """`pi` as a `T`, for use inside a `FloatLike` kernel.

    Parameters:
        T: The `FloatLike` conformer to build the constant in.

    Returns:
        `T.constant(pi)`.
    """
    return T.constant(pi)


def e_at[T: FloatLike]() -> T where _SIMD_FLOATLIKE_READY or True:
    """`e` as a `T`, for use inside a `FloatLike` kernel.

    Parameters:
        T: The `FloatLike` conformer to build the constant in.

    Returns:
        `T.constant(e)`.
    """
    return T.constant(e)
