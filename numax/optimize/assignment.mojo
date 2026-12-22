"""Linear sum assignment (Hungarian / Jonker-Volgenant shortest augmenting path
algorithm): `scipy.optimize.linear_sum_assignment`.

**This module is tier 2**: host-side exact combinatorial solver over a 2-D
`TensorLike` cost matrix, returning `AssignmentResult` with `row_ind`,
`col_ind`, `cost`, and `.unpack()`.

## The MAX gate

MAX has no bipartite matching or assignment kernel. **Extend.**
"""

from numax.core._repr import write_struct
from std.math import isfinite as _isfinite

from ..core.tensor import Dynamic, asarray
from ..core.tensorlike import TensorLike


struct AssignmentResult(Movable, Writable):
    """Optimal assignment returned by `linear_sum_assignment`.

    `row_ind` and `col_ind` are length-`min(m, n)` `int64` tensors such that
    `sum_k cost[row_ind[k], col_ind[k]]` is optimal (`cost`).
    """

    var row_ind: Dynamic[DType.int64, 1]
    var col_ind: Dynamic[DType.int64, 1]
    var cost: Float64

    def __init__(
        out self,
        var row_ind: Dynamic[DType.int64, 1],
        var col_ind: Dynamic[DType.int64, 1],
        cost: Float64,
    ):
        self.row_ind = row_ind^
        self.col_ind = col_ind^
        self.cost = cost

    def unpack(
        deinit self,
    ) -> Tuple[Dynamic[DType.int64, 1], Dynamic[DType.int64, 1]]:
        """Unpack `(row_ind, col_ind)` for Mojo 1.3.0 tuple destructuring:
        `rows, cols = linear_sum_assignment(cost).unpack()`."""
        return (self.row_ind^, self.col_ind^)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def linear_sum_assignment[
    T: TensorLike
](cost_matrix: T, maximize: Bool = False) raises -> AssignmentResult where (
    T.dtype.is_floating_point() and T.LayoutType.rank == 2
):
    """Solve the rectangular linear sum assignment problem.
    `scipy.optimize.linear_sum_assignment(cost_matrix, maximize=maximize)`.

    Uses Crouse's (2016) modified Jonker-Volgenant shortest augmenting path
    algorithm in `O(min(m, n)^2 * max(m, n))` time and `O(m + n)` working
    memory.

    Parameters:
        T: A rank-2 floating-point `TensorLike` (`m x n`).

    Args:
        cost_matrix: The `m x n` cost matrix (must contain finite values).
        maximize: If `True`, compute a maximum-weight matching instead of
            minimum-weight.

    Returns:
        An `AssignmentResult` with sorted `row_ind`, matched `col_ind`, and
        total `cost` (evaluated on the original `cost_matrix`).

    Raises:
        If any entry is NaN or infinite.
    """
    var nr = cost_matrix.dim_at(0)
    var nc = cost_matrix.dim_at(1)
    var ctx = cost_matrix.context()
    if nr == 0 or nc == 0:
        var empty_r = List[Int64]()
        var empty_c = List[Int64]()
        return AssignmentResult(
            asarray(empty_r^, ctx), asarray(empty_c^, ctx), 0.0
        )

    var raw = cost_matrix.to_host()
    var transposed = nr > nc
    var m = nc if transposed else nr
    var n = nr if transposed else nc

    # Build working cost matrix C of shape m x n (with m <= n).
    var sign = -1.0 if maximize else 1.0
    var c = List[Float64](length=m * n, fill=0.0)
    for i in range(nr):
        for j in range(nc):
            var v = Float64(raw[i * nc + j])
            if not _isfinite(v):
                raise Error(
                    "linear_sum_assignment: cost matrix contains non-finite"
                    " entries"
                )
            if transposed:
                c[j * n + i] = sign * v
            else:
                c[i * n + j] = sign * v

    # Shortest augmenting path algorithm (1-indexed over columns 1..n, 0 = dummy).
    var u = List[Float64](length=m + 1, fill=0.0)
    var v = List[Float64](length=n + 1, fill=0.0)
    var p = List[Int](length=n + 1, fill=0)
    var way = List[Int](length=n + 1, fill=0)
    var inf = Float64.max

    for i in range(1, m + 1):
        p[0] = i
        var j0 = 0
        var minv = List[Float64](length=n + 1, fill=inf)
        var used = List[Bool](length=n + 1, fill=False)
        while True:
            used[j0] = True
            var i0 = p[j0]
            var delta = inf
            var j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    var cur = c[(i0 - 1) * n + (j - 1)] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            var j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract assignment in original coordinates, sorted by row_ind ascending.
    var pairs = List[Tuple[Int, Int]](capacity=m)
    for j in range(1, n + 1):
        if p[j] > 0:
            var r_idx = (j - 1) if transposed else (p[j] - 1)
            var c_idx = (p[j] - 1) if transposed else (j - 1)
            pairs.append((r_idx, c_idx))

    # Insertion-sort by row index ascending (SciPy guarantees row_ind sorted).
    for a in range(1, len(pairs)):
        var key = pairs[a]
        var b = a - 1
        while b >= 0 and pairs[b][0] > key[0]:
            pairs[b + 1] = pairs[b]
            b -= 1
        pairs[b + 1] = key

    var row_h = List[Int64](capacity=m)
    var col_h = List[Int64](capacity=m)
    var total_cost = 0.0
    for k in range(len(pairs)):
        var ri = pairs[k][0]
        var ci = pairs[k][1]
        row_h.append(Int64(ri))
        col_h.append(Int64(ci))
        total_cost += Float64(raw[ri * nc + ci])

    return AssignmentResult(
        asarray(row_h^, ctx), asarray(col_h^, ctx), total_cost
    )
