"""Differentiation by tracing at compile time: the engine behind
`numax.core.autodiff`.

A tier-1 kernel never branches on data, so running it once on a recording
`FloatLike` gives an expression graph that is complete for every input.
`_Traced` is that conformer. The compile-time interpreter runs the kernel on
it, `_Tape.gradient` appends the reverse-mode derivative as more nodes of
the same graph, and `_emit` unrolls what the outputs need into straight-line
arithmetic on any other `FloatLike`. Nothing of the tape is left at run
time: no allocation, no dispatch, and so nothing a GPU kernel cannot hold.

**Tier 1** as emitted. The graph is built once per instantiation.

Three simplifications are made while recording, all exact in IEEE
arithmetic: an operation on literals is evaluated, a repeated operation is
the node it repeats, and multiplying or dividing by `1` is dropped.
`x + 0` and `x * 0` are kept, because `-0.0`, infinities and NaN make them
differ from `x` and `0`. A partial derivative no path contributes to is
never formed at all.
"""

from std.collections import Array

from .numeric import FloatLike

comptime _INPUT = 0
comptime _CONST = 1
comptime _ADD = 2
comptime _MUL = 3
comptime _DIV = 4
comptime _NEG = 5
comptime _EXP = 6
comptime _LN = 7
comptime _SQRT = 8
comptime _ERF = 9
comptime _ERFC = 10
comptime _SIN = 11
comptime _COS = 12
comptime _ABS = 13
comptime _COPYSIGN = 14
comptime _FLOOR = 15
comptime _CEIL = 16
comptime _TRUNC = 17

comptime _TWO_OVER_SQRT_PI = 1.1283791670955126


@fieldwise_init
struct _Node(ImplicitlyCopyable):
    """One operation. `a` and `b` index earlier nodes, or are `-1`; an
    `_INPUT` keeps its position in `a` and a `_CONST` its value in `c`."""

    var op: Int
    var a: Int
    var b: Int
    var c: Float64


def _folds(op: Int) -> Bool:
    """Whether `op` on literals can be evaluated while recording. These
    three go through `std.math`, whose `float64` transcendentals an NVIDIA
    target rejects even at compile time."""
    return op != _SIN and op != _COS and op != _ERFC


def _fold(op: Int, a: Float64, b: Float64) -> Float64:
    """`op` on literals. `op` must satisfy `_folds`."""
    if op == _ADD:
        return a + b
    if op == _MUL:
        return a * b
    if op == _DIV:
        return a / b
    if op == _NEG:
        return -a
    if op == _EXP:
        return a.exp()
    if op == _LN:
        return a.ln()
    if op == _SQRT:
        return a.sqrt()
    if op == _ERF:
        return a.erf()
    if op == _ABS:
        return a.abs()
    if op == _COPYSIGN:
        return a.copysign(b)
    if op == _FLOOR:
        return a.floor()
    if op == _CEIL:
        return a.ceil()
    return a.trunc()


struct _Tape(Copyable):
    """A graph under construction, in evaluation order."""

    var nodes: List[_Node]
    var slots: List[Int]
    """An open-addressed table of node indices, `-1` where empty, so a
    repeated operation is found without scanning `nodes`."""

    var limit: Int
    """The node count at which recording stops."""

    var full: Bool
    """Whether recording stopped, at `limit` or at a literal that could not
    be folded. Every index is meaningless from then on."""

    def __init__(out self, limit: Int):
        self.limit = limit
        self.full = False
        self.nodes = List[_Node]()
        self.slots = List[Int](length=64, fill=-1)

    def _slot(self, node: _Node) -> Int:
        """Where `node` is in `slots`, or the empty slot it belongs in."""
        var bits = node.c.to_bits()
        var h = UInt64(node.op) * 0x9E3779B97F4A7C15
        h = (h ^ UInt64(node.a + 1)) * 0xBF58476D1CE4E5B9
        h = (h ^ UInt64(node.b + 1)) * 0x94D049BB133111EB
        h = (h ^ UInt64(bits)) * 0x9E3779B97F4A7C15
        h ^= h >> 32
        var mask = len(self.slots) - 1
        var at = Int(h & UInt64(mask))
        while self.slots[at] >= 0:
            var other = self.nodes[self.slots[at]]
            if (
                other.op == node.op
                and other.a == node.a
                and other.b == node.b
                and other.c.to_bits() == bits
            ):
                return at
            at = (at + 1) & mask
        return at

    def push(mut self, node: _Node) -> Int:
        """The index of `node`, appended unless it is there already. Once
        the tape is full this is `0` and nothing is recorded, so a kernel
        that loops for long costs the compiler its loop and no more."""
        if self.full:
            return 0
        var at = self._slot(node)
        if self.slots[at] >= 0:
            return self.slots[at]
        if len(self.nodes) == self.limit:
            self.full = True
            return 0
        self.nodes.append(node)
        self.slots[at] = len(self.nodes) - 1
        if 2 * len(self.nodes) > len(self.slots):
            self.slots = List[Int](length=2 * len(self.slots), fill=-1)
            for i in range(len(self.nodes)):
                self.slots[self._slot(self.nodes[i])] = i
        return len(self.nodes) - 1

    def constant(mut self, c: Float64) -> Int:
        return self.push(_Node(_CONST, -1, -1, c))

    def is_constant(self, i: Int) -> Bool:
        return self.nodes[i].op == _CONST

    def is_one(self, i: Int) -> Bool:
        return self.is_constant(i) and self.nodes[i].c == 1.0

    def apply(mut self, op: Int, a: Int, b: Int = -1) -> Int:
        """The node for `op(a, b)`, simplified where that is exact."""
        if self.full:
            return 0
        if self.is_constant(a) and (b < 0 or self.is_constant(b)):
            var other = self.nodes[b].c if b >= 0 else 0.0
            return self.constant(_fold(op, self.nodes[a].c, other))
        if (op == _MUL or op == _DIV) and self.is_one(b):
            return a
        if op == _MUL and self.is_one(a):
            return b
        if op == _NEG and self.nodes[a].op == _NEG:
            return self.nodes[a].a
        return self.push(_Node(op, a, b, 0.0))

    def gradient(mut self, root: Int, inputs: Int) -> List[Int]:
        """Append `d root / d input` for inputs `0 .. inputs`, by one
        reverse sweep. Applying it to one of its own results gives a second
        derivative.

        The rules are `Dual`'s, including its choices where there is no
        derivative: `sign(0) = +1` in `abs` and `copysign`, and zero through
        `floor`, `ceil` and `trunc`.
        """
        if self.full:
            return List[Int](length=inputs, fill=0)
        var adjoint = List[Int](length=root + 1, fill=-1)
        adjoint[root] = self.constant(1.0)
        for i in range(root, -1, -1):
            var g = adjoint[i]
            if g < 0:
                continue
            var node = self.nodes[i]
            var a = node.a
            var b = node.b
            if node.op == _ADD:
                self._accumulate(adjoint, a, g)
                self._accumulate(adjoint, b, g)
            elif node.op == _MUL:
                self._accumulate(adjoint, a, self.apply(_MUL, g, b))
                self._accumulate(adjoint, b, self.apply(_MUL, g, a))
            elif node.op == _DIV:
                var q = self.apply(_DIV, g, b)
                self._accumulate(adjoint, a, q)
                var t = self.apply(_MUL, q, i)
                self._accumulate(adjoint, b, self.apply(_NEG, t))
            elif node.op == _NEG:
                self._accumulate(adjoint, a, self.apply(_NEG, g))
            elif node.op == _EXP:
                self._accumulate(adjoint, a, self.apply(_MUL, g, i))
            elif node.op == _LN:
                self._accumulate(adjoint, a, self.apply(_DIV, g, a))
            elif node.op == _SQRT:
                var twice = self.apply(_MUL, self.constant(2.0), i)
                self._accumulate(adjoint, a, self.apply(_DIV, g, twice))
            elif node.op == _ERF or node.op == _ERFC:
                var square = self.apply(_MUL, a, a)
                var bell = self.apply(_EXP, self.apply(_NEG, square))
                var scale = self.apply(
                    _MUL, self.constant(_TWO_OVER_SQRT_PI), bell
                )
                var t = self.apply(_MUL, g, scale)
                if node.op == _ERFC:
                    t = self.apply(_NEG, t)
                self._accumulate(adjoint, a, t)
            elif node.op == _SIN:
                var c = self.apply(_COS, a)
                self._accumulate(adjoint, a, self.apply(_MUL, g, c))
            elif node.op == _COS:
                var s = self.apply(_NEG, self.apply(_SIN, a))
                self._accumulate(adjoint, a, self.apply(_MUL, g, s))
            elif node.op == _ABS or node.op == _COPYSIGN:
                var one = self.constant(1.0)
                var sign = self.apply(_COPYSIGN, one, a)
                if node.op == _COPYSIGN:
                    sign = self.apply(_MUL, sign, self.apply(_COPYSIGN, one, b))
                self._accumulate(adjoint, a, self.apply(_MUL, g, sign))
        var out = List[Int]()
        for i in range(inputs):
            # Inputs are the first nodes of every tape.
            var g = adjoint[i] if i <= root else -1
            out.append(g if g >= 0 else self.constant(0.0))
        return out^

    def _accumulate(mut self, mut adjoint: List[Int], i: Int, g: Int):
        if self.is_constant(i):
            return
        adjoint[i] = self.apply(_ADD, adjoint[i], g) if adjoint[i] >= 0 else g


struct _Traced(FloatLike, ImplicitlyCopyable):
    """The `FloatLike` that records instead of computing: a node of the tape
    it points at, or a literal, which needs no tape. Compile time only."""

    var tape: Optional[Pointer[_Tape, MutUntrackedOrigin]]
    var index: Int
    var literal: Float64
    var known: Bool
    """`False` for a literal that could not be folded, and for every literal
    computed from it. Meeting a tape, it stops the recording."""

    def __init__(out self, literal: Float64, known: Bool = True):
        self.tape = None
        self.index = -1
        self.literal = literal
        self.known = known

    def __init__(
        out self, tape: Pointer[_Tape, MutUntrackedOrigin], index: Int
    ):
        self.tape = tape
        self.index = index
        self.literal = 0.0
        self.known = True

    def on(self, tape: Pointer[_Tape, MutUntrackedOrigin]) -> Int:
        """This value's index on `tape`, recording a literal there."""
        if self.tape:
            return self.index
        if not self.known:
            tape[].full = True
        return tape[].constant(self.literal)

    def _unary(self, op: Int) -> Self:
        if not self.tape:
            if not self.known or not _folds(op):
                return Self(0.0, known=False)
            return Self(_fold(op, self.literal, 0.0))
        var tape = self.tape.value()
        return Self(tape, tape[].apply(op, self.index))

    def _binary(self, op: Int, rhs: Self) -> Self:
        if not self.tape and not rhs.tape:
            if not self.known or not rhs.known:
                return Self(0.0, known=False)
            return Self(_fold(op, self.literal, rhs.literal))
        var tape = self.tape.value() if self.tape else rhs.tape.value()
        var a = self.on(tape)
        var b = rhs.on(tape)
        return Self(tape, tape[].apply(op, a, b))

    @staticmethod
    def one() -> Self:
        return Self(1.0)

    @staticmethod
    def constant(v: Float64) -> Self:
        return Self(v)

    def __add__(self, rhs: Self) -> Self:
        return self._binary(_ADD, rhs)

    def __mul__(self, rhs: Self) -> Self:
        return self._binary(_MUL, rhs)

    def __truediv__(self, rhs: Self) -> Self:
        return self._binary(_DIV, rhs)

    def __neg__(self) -> Self:
        return self._unary(_NEG)

    def exp(self) -> Self:
        return self._unary(_EXP)

    def ln(self) -> Self:
        return self._unary(_LN)

    def sqrt(self) -> Self:
        return self._unary(_SQRT)

    def erf(self) -> Self:
        return self._unary(_ERF)

    def erfc(self) -> Self:
        return self._unary(_ERFC)

    def sin(self) -> Self:
        return self._unary(_SIN)

    def cos(self) -> Self:
        return self._unary(_COS)

    def abs(self) -> Self:
        return self._unary(_ABS)

    def copysign(self, sign_source: Self) -> Self:
        return self._binary(_COPYSIGN, sign_source)

    def floor(self) -> Self:
        return self._unary(_FLOOR)

    def ceil(self) -> Self:
        return self._unary(_CEIL)

    def trunc(self) -> Self:
        return self._unary(_TRUNC)


struct _Graph(Copyable):
    """A finished graph: only the nodes its outputs need."""

    var nodes: List[_Node]
    var outputs: List[Int]

    def __init__(out self, tape: _Tape, outputs: List[Int]):
        var count = len(tape.nodes)
        var live = List[Bool](length=count, fill=False)
        for i in range(len(outputs)):
            live[outputs[i]] = True
        for i in range(count - 1, -1, -1):
            var node = tape.nodes[i]
            if live[i] and node.op != _INPUT:
                if node.a >= 0:
                    live[node.a] = True
                if node.b >= 0:
                    live[node.b] = True
        var moved = List[Int](length=count, fill=-1)
        self.nodes = List[_Node]()
        for i in range(count):
            if not live[i]:
                continue
            var node = tape.nodes[i]
            if node.op != _INPUT:
                if node.a >= 0:
                    node.a = moved[node.a]
                if node.b >= 0:
                    node.b = moved[node.b]
            moved[i] = len(self.nodes)
            self.nodes.append(node)
        self.outputs = List[Int]()
        for i in range(len(outputs)):
            self.outputs.append(moved[outputs[i]])


comptime _LIMIT = 512
"""The most nodes a derivative may take and still be traced. Unrolling costs
the compiler about two seconds at 512 nodes and grows faster than linearly;
past it the callers use `Gradient`."""


def _inputs(mut tape: _Tape, n: Int):
    """Make the first `n` nodes of `tape` its inputs."""
    for i in range(n):
        _ = tape.push(_Node(_INPUT, i, -1, 0.0))


def _recorders[n: Int](mut tape: _Tape) -> Array[_Traced, n]:
    """Inputs `0 .. n` of `tape`, to run a kernel on."""
    var here = Pointer(to=tape).unsafe_origin_cast[MutUntrackedOrigin]()
    var x = Array[_Traced, n](fill=_Traced(0.0))
    for i in range(n):
        x[i] = _Traced(here, i)
    return x^


def _record(mut tape: _Tape, y: _Traced) -> Int:
    """The node of a kernel's result, which may be a literal."""
    return y.on(Pointer(to=tape).unsafe_origin_cast[MutUntrackedOrigin]())


def _finish(tape: _Tape, var outputs: List[Int]) -> _Graph:
    """The graph of `outputs`, or one with no outputs if recording
    stopped."""
    if tape.full:
        outputs.clear()
    return _Graph(tape, outputs)


def _value_and_grad_graph[
    n: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> T
]() -> _Graph:
    """`f` and its `n` partials, in that order."""
    var tape = _Tape(_LIMIT)
    _inputs(tape, n)
    var root = _record(tape, f[_Traced](_recorders[n](tape)))
    var outputs = List[Int]()
    outputs.append(root)
    outputs.extend(tape.gradient(root, n))
    return _finish(tape, outputs^)


def _jacobian_graph[
    n: Int, m: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> Array[T, m]
]() -> _Graph:
    """The `m * n` partials of `f`, by rows: one reverse sweep an output."""
    var tape = _Tape(_LIMIT)
    _inputs(tape, n)
    var ys = f[_Traced](_recorders[n](tape))
    var outputs = List[Int]()
    for i in range(m):
        outputs.extend(tape.gradient(_record(tape, ys[i]), n))
    return _finish(tape, outputs^)


def _hessian_graph[
    n: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> T
]() -> _Graph:
    """The `n * n` second partials of `f`, by rows: the sweep applied to
    each of its own results."""
    var tape = _Tape(_LIMIT)
    _inputs(tape, n)
    var root = _record(tape, f[_Traced](_recorders[n](tape)))
    var first = tape.gradient(root, n)
    var outputs = List[Int]()
    for i in range(n):
        outputs.extend(tape.gradient(first[i], n))
    return _finish(tape, outputs^)


def _hvp_graph[
    n: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> T
]() -> _Graph:
    """The gradient of `grad f(x) . v`, over inputs `x` then `v`."""
    var tape = _Tape(_LIMIT)
    _inputs(tape, 2 * n)
    var root = _record(tape, f[_Traced](_recorders[n](tape)))
    var first = tape.gradient(root, n)
    var along = tape.constant(0.0)
    for i in range(n):
        var term = tape.apply(_MUL, first[i], n + i)
        along = tape.apply(_ADD, along, term) if i > 0 else term
    return _finish(tape, tape.gradient(along, n))


comptime _BLOCK = 32
"""Nodes unrolled at a time. Reading one node of a compile-time list costs
the compiler the whole list, so unrolling a graph in one loop is quadratic
in its size; `_emit_nodes` halves the list down to this first."""


def _part[
    E: Copyable & Deinitable
](values: List[E], start: Int, stop: Int) -> List[E]:
    """`values[start:stop]`."""
    var out = List[E]()
    for i in range(start, stop):
        out.append(values[i].copy())
    return out^


@always_inline
def _emit_nodes[
    T: FloatLike, n: Int, count: Int, //, nodes: List[_Node], start: Int
](x: Array[T, n], mut v: Array[T, count]):
    """Evaluate `nodes`, the ones at `start` onward, into `v`."""
    comptime size = len(nodes)
    comptime if size > _BLOCK:
        comptime half = size // 2
        _emit_nodes[_part(nodes, 0, half), start](x, v)
        _emit_nodes[_part(nodes, half, size), start + half](x, v)
        return

    comptime for k in range(size if size <= _BLOCK else 0):
        comptime i = start + k
        comptime node = nodes[k]
        comptime op = node.op
        comptime a = node.a
        comptime b = node.b
        comptime if op == _INPUT:
            v[i] = x[a].copy()
        elif op == _CONST:
            v[i] = T.constant(node.c)
        elif op == _ADD:
            v[i] = v[a] + v[b]
        elif op == _MUL:
            v[i] = v[a] * v[b]
        elif op == _DIV:
            v[i] = v[a] / v[b]
        elif op == _COPYSIGN:
            v[i] = v[a].copysign(v[b])
        elif op == _NEG:
            v[i] = -v[a]
        elif op == _EXP:
            v[i] = v[a].exp()
        elif op == _LN:
            v[i] = v[a].ln()
        elif op == _SQRT:
            v[i] = v[a].sqrt()
        elif op == _ERF:
            v[i] = v[a].erf()
        elif op == _ERFC:
            v[i] = v[a].erfc()
        elif op == _SIN:
            v[i] = v[a].sin()
        elif op == _COS:
            v[i] = v[a].cos()
        elif op == _ABS:
            v[i] = v[a].abs()
        elif op == _FLOOR:
            v[i] = v[a].floor()
        elif op == _CEIL:
            v[i] = v[a].ceil()
        else:
            v[i] = v[a].trunc()


@always_inline
def _emit_outputs[
    T: FloatLike, count: Int, m: Int, //, outputs: List[Int], start: Int
](v: Array[T, count], mut out: Array[T, m]):
    """Copy the nodes in `outputs` to `out[start:]`."""
    comptime size = len(outputs)
    comptime if size > _BLOCK:
        comptime half = size // 2
        _emit_outputs[_part(outputs, 0, half), start](v, out)
        _emit_outputs[_part(outputs, half, size), start + half](v, out)
        return

    comptime for j in range(size if size <= _BLOCK else 0):
        comptime at = outputs[j]
        out[start + j] = v[at].copy()


@always_inline
def _emit[
    T: FloatLike, n: Int, //, graph: _Graph, m: Int
](x: Array[T, n]) -> Array[T, m]:
    """Evaluate `graph`, unrolled at compile time."""
    comptime count = len(graph.nodes)
    var v = Array[T, count](fill=T.constant(0.0))
    _emit_nodes[graph.nodes.copy(), 0](x, v)
    var out = Array[T, m](fill=T.constant(0.0))
    _emit_outputs[graph.outputs.copy(), 0](v, out)
    return out^
