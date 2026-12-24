"""`SIMD` conforms to `FloatLike` for a caller that has done nothing first.

Every other suite touches `FloatLike`, `Dual` or a sibling kernel before it
passes a `Float64` variable, and that hid a lookup Mojo does lazily: from
any module but `main`, `j0(x)` failed to compile with "`Float64` does not
conform to trait `FloatLike`". This file imports one kernel and nothing
else, so it stops building if `FloatLike` stops asking for the conformance
itself (`numax/core/numeric.mojo`).
"""

from std.testing import TestSuite, assert_almost_equal

from numax.special import j0


def test_a_float64_variable_is_floatlike() raises:
    var x = Float64(1)
    assert_almost_equal(j0(x), 0.7651976865579666, atol=1e-7)


def test_a_float32_vector_variable_is_floatlike() raises:
    var x = SIMD[DType.float32, 4](1)
    assert_almost_equal(
        j0(x), SIMD[DType.float32, 4](0.7651976865579666), atol=1e-6
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
