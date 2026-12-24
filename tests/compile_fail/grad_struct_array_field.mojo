# expect: a field is either a `T` or independent of `T`
"""`grad_struct` finds parameters field by field, so a field that holds
several of them is refused rather than copied through undifferentiated."""

from std.collections import Array

from numax import FloatLike, grad_struct


@fieldwise_init
struct Weights[T: FloatLike](Copyable):
    var bias: Self.T
    var w: Array[Self.T, 3]


def loss[T: FloatLike](p: Weights[T]) -> T:
    return p.w[0] * p.bias


def main() raises:
    var p = Weights[Float64](0.5, Array[Float64, 3](fill=1.0))
    _ = grad_struct[Weights, loss](p)
