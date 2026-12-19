"""Compressed and coordinate sparse matrix formats (`CSRMatrix`, `CSCMatrix`,
`COOMatrix`) backed by MAX `Dynamic` `Tensor`s (CPU- or GPU-resident).

MAX 26.8 ships no `sparse` kernel root, so `numax.sparse` implements these
formats in MAX's `TileTensor`/`DeviceContext` idiom (`Extend` under
`docs/parity.md`). Every format stores its arrays in `Dynamic[dtype, 1]` and
`Dynamic[DType.int32, 1]` tensors, so a sparse matrix lives natively on either
host or accelerator memory and transfers cleanly with `.to(ctx)` / `.cpu()` /
`.gpu(ctx)`.
"""

from std.math import abs as _abs
from std.random import Random

from layout import row_major
from max.gpu.host import DeviceContext

from numax.core.tensor import Dynamic, _dyn_shape
from numax.core.tensorlike import TensorLike


def _dl1(n: Int) -> Dynamic[DType.float32, 1].LayoutType:
    return row_major(_dyn_shape[1](n))


def _dl2(m: Int, n: Int) -> Dynamic[DType.float32, 2].LayoutType:
    return row_major(_dyn_shape[2](m, n))


# ===========================================================================
# COOMatrix (Coordinate format)
# ===========================================================================


struct COOMatrix[dtype: DType](Movable):
    """Sparse matrix in coordinate (triplet) format: `(row[k], col[k], data[k])`.

    Duplicate coordinates are permitted; `.tocsr()`, `.tocsc()`, and
    `.sum_duplicates()` sum duplicates automatically (matching `scipy.sparse`).
    """

    var data: Dynamic[Self.dtype, 1]
    var row: Dynamic[DType.int32, 1]
    var col: Dynamic[DType.int32, 1]
    var nrows: Int
    var ncols: Int

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var data: Dynamic[Self.dtype, 1],
        var row: Dynamic[DType.int32, 1],
        var col: Dynamic[DType.int32, 1],
    ) raises:
        if nrows < 0 or ncols < 0:
            raise Error("COOMatrix: dimensions must be non-negative")
        if data.size() != row.size() or data.size() != col.size():
            raise Error("COOMatrix: data, row, and col must have equal length")
        self.nrows = nrows
        self.ncols = ncols
        self.data = data^
        self.row = row^
        self.col = col^

    @staticmethod
    def from_host(
        nrows: Int,
        ncols: Int,
        data: List[Scalar[Self.dtype]],
        row: List[Int32],
        col: List[Int32],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Self:
        var n = len(data)
        if n != len(row) or n != len(col):
            raise Error("COOMatrix.from_host: array lengths must match")
        var d_t = Dynamic[Self.dtype, 1](_dl1(n), data.copy(), ctx)
        var r_t = Dynamic[DType.int32, 1](_dl1(n), row.copy(), ctx)
        var c_t = Dynamic[DType.int32, 1](_dl1(n), col.copy(), ctx)
        return Self(nrows, ncols, d_t^, r_t^, c_t^)

    def nnz(self) -> Int:
        return self.data.size()

    def is_on_device(self) -> Bool:
        return not self.data.on_host()

    def context(self) raises -> DeviceContext.Unknown:
        return self.data.context()

    def to(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.to(ctx)
        var r = self.row.to(ctx)
        var c = self.col.to(ctx)
        return Self(self.nrows, self.ncols, d^, r^, c^)

    def cpu(self) raises -> Self:
        return self.to(DeviceContext.cpu())

    def gpu(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.gpu(ctx)
        var r = self.row.gpu(ctx)
        var c = self.col.gpu(ctx)
        return Self(self.nrows, self.ncols, d^, r^, c^)

    def transpose(self) raises -> Self:
        var d = self.data.copy()
        var r = self.col.copy()
        var c = self.row.copy()
        return Self(self.ncols, self.nrows, d^, r^, c^)

    def todense(self) raises -> Dynamic[Self.dtype, 2]:
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_row = self.row.to_host()
        var h_col = self.col.to_host()
        var out = List[Scalar[Self.dtype]](
            length=self.nrows * self.ncols, fill=Scalar[Self.dtype](0)
        )
        for k in range(len(h_data)):
            var r = Int(h_row[k])
            var c = Int(h_col[k])
            out[r * self.ncols + c] += h_data[k]
        return Dynamic[Self.dtype, 2](_dl2(self.nrows, self.ncols), out^, ctx)

    def tocsr(self) raises -> CSRMatrix[Self.dtype]:
        """Convert to canonical CSR (sorted column indices, duplicates summed).
        """
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_row = self.row.to_host()
        var h_col = self.col.to_host()
        var nnz = len(h_data)

        # Count entries per row.
        var indptr = List[Int32](length=self.nrows + 1, fill=Int32(0))
        for k in range(nnz):
            var r = Int(h_row[k])
            if r < 0 or r >= self.nrows:
                raise Error("COOMatrix.tocsr: row index out of range")
            var c = Int(h_col[k])
            if c < 0 or c >= self.ncols:
                raise Error("COOMatrix.tocsr: col index out of range")
            indptr[r + 1] += Int32(1)
        for r in range(self.nrows):
            indptr[r + 1] += indptr[r]

        # Scatter into row buckets.
        var cursor = indptr.copy()
        var tmp_col = List[Int32](length=nnz, fill=Int32(0))
        var tmp_val = List[Scalar[Self.dtype]](
            length=nnz, fill=Scalar[Self.dtype](0)
        )
        for k in range(nnz):
            var r = Int(h_row[k])
            var pos = Int(cursor[r])
            tmp_col[pos] = h_col[k]
            tmp_val[pos] = h_data[k]
            cursor[r] += Int32(1)

        # Sort each row by column and merge duplicates.
        var out_indptr = List[Int32](length=self.nrows + 1, fill=Int32(0))
        var out_indices = List[Int32](capacity=nnz)
        var out_data = List[Scalar[Self.dtype]](capacity=nnz)

        for r in range(self.nrows):
            var start = Int(indptr[r])
            var end = Int(indptr[r + 1])
            # Insertion sort inside row bucket (short rows) or introsort.
            _sort_row_pairs[Self.dtype](tmp_col, tmp_val, start, end)
            var p = start
            while p < end:
                var col_idx = tmp_col[p]
                var acc = tmp_val[p]
                p += 1
                while p < end and tmp_col[p] == col_idx:
                    acc += tmp_val[p]
                    p += 1
                out_indices.append(col_idx)
                out_data.append(acc)
            out_indptr[r + 1] = Int32(len(out_indices))

        return CSRMatrix[Self.dtype].from_host(
            self.nrows, self.ncols, out_data, out_indices, out_indptr, ctx
        )

    def tocsc(self) raises -> CSCMatrix[Self.dtype]:
        return self.tocsr().tocsc()

    def sum_duplicates(self) raises -> Self:
        return self.tocsr().tocoo()


# ===========================================================================
# CSRMatrix (Compressed Sparse Row)
# ===========================================================================


struct CSRMatrix[dtype: DType](Movable):
    """Sparse matrix in Compressed Sparse Row (CSR) format.

    Row `i` occupies `indices[indptr[i] : indptr[i + 1]]` with corresponding
    values `data[indptr[i] : indptr[i + 1]]`. All three arrays are MAX
    `Dynamic` 1D `Tensor`s and live together on either CPU or GPU.
    """

    var data: Dynamic[Self.dtype, 1]
    var indices: Dynamic[DType.int32, 1]
    var indptr: Dynamic[DType.int32, 1]
    var nrows: Int
    var ncols: Int

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var data: Dynamic[Self.dtype, 1],
        var indices: Dynamic[DType.int32, 1],
        var indptr: Dynamic[DType.int32, 1],
    ) raises:
        if nrows < 0 or ncols < 0:
            raise Error("CSRMatrix: dimensions must be non-negative")
        if data.size() != indices.size():
            raise Error("CSRMatrix: data and indices must have equal length")
        if indptr.size() != nrows + 1:
            raise Error("CSRMatrix: indptr must have length nrows + 1")
        self.nrows = nrows
        self.ncols = ncols
        self.data = data^
        self.indices = indices^
        self.indptr = indptr^

    @staticmethod
    def from_host(
        nrows: Int,
        ncols: Int,
        data: List[Scalar[Self.dtype]],
        indices: List[Int32],
        indptr: List[Int32],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Self:
        var nnz = len(data)
        if nnz != len(indices):
            raise Error("CSRMatrix.from_host: data and indices length mismatch")
        if len(indptr) != nrows + 1:
            raise Error(
                "CSRMatrix.from_host: indptr must have length nrows + 1"
            )
        var d_t = Dynamic[Self.dtype, 1](_dl1(nnz), data.copy(), ctx)
        var idx_t = Dynamic[DType.int32, 1](_dl1(nnz), indices.copy(), ctx)
        var ptr_t = Dynamic[DType.int32, 1](_dl1(nrows + 1), indptr.copy(), ctx)
        return Self(nrows, ncols, d_t^, idx_t^, ptr_t^)

    @staticmethod
    def from_dense[
        T: TensorLike
    ](a: T, tol: Scalar[Self.dtype] = Scalar[Self.dtype](0)) raises -> Self:
        """Compress a dense 2D `TensorLike` into a `CSRMatrix` on `a`'s device.
        """
        if T.rank != 2:
            raise Error("CSRMatrix.from_dense: input must be 2D")
        var nrows = a.dim_at(0)
        var ncols = a.dim_at(1)
        var ctx = a.context()
        var host = a.to_host()
        var indptr = List[Int32](length=nrows + 1, fill=Int32(0))
        var indices = List[Int32]()
        var data = List[Scalar[Self.dtype]]()
        for r in range(nrows):
            var base = r * ncols
            for c in range(ncols):
                var v = host[base + c].cast[Self.dtype]()
                if _abs(v) > tol:
                    indices.append(Int32(c))
                    data.append(v)
            indptr[r + 1] = Int32(len(indices))
        return Self.from_host(nrows, ncols, data, indices, indptr, ctx)

    def nnz(self) -> Int:
        return self.data.size()

    def is_on_device(self) -> Bool:
        return not self.data.on_host()

    def context(self) raises -> DeviceContext.Unknown:
        return self.data.context()

    def copy(self) raises -> Self:
        var d = self.data.copy()
        var idx = self.indices.copy()
        var ptr = self.indptr.copy()
        return Self(self.nrows, self.ncols, d^, idx^, ptr^)

    def to(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.to(ctx)
        var idx = self.indices.to(ctx)
        var ptr = self.indptr.to(ctx)
        return Self(self.nrows, self.ncols, d^, idx^, ptr^)

    def cpu(self) raises -> Self:
        return self.to(DeviceContext.cpu())

    def gpu(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.gpu(ctx)
        var idx = self.indices.gpu(ctx)
        var ptr = self.indptr.gpu(ctx)
        return Self(self.nrows, self.ncols, d^, idx^, ptr^)

    def todense(self) raises -> Dynamic[Self.dtype, 2]:
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var out = List[Scalar[Self.dtype]](
            length=self.nrows * self.ncols, fill=Scalar[Self.dtype](0)
        )
        for r in range(self.nrows):
            var s = Int(h_ptr[r])
            var e = Int(h_ptr[r + 1])
            var base = r * self.ncols
            for p in range(s, e):
                out[base + Int(h_idx[p])] += h_data[p]
        return Dynamic[Self.dtype, 2](_dl2(self.nrows, self.ncols), out^, ctx)

    def tocoo(self) raises -> COOMatrix[Self.dtype]:
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var rows = List[Int32](length=len(h_data), fill=Int32(0))
        for r in range(self.nrows):
            for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
                rows[p] = Int32(r)
        return COOMatrix[Self.dtype].from_host(
            self.nrows, self.ncols, h_data, rows, h_idx, ctx
        )

    def tocsc(self) raises -> CSCMatrix[Self.dtype]:
        """Convert CSR to canonical CSC (sorted row indices per column)."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var nnz = len(h_data)

        var col_ptr = List[Int32](length=self.ncols + 1, fill=Int32(0))
        for p in range(nnz):
            col_ptr[Int(h_idx[p]) + 1] += Int32(1)
        for c in range(self.ncols):
            col_ptr[c + 1] += col_ptr[c]

        var cursor = col_ptr.copy()
        var row_idx = List[Int32](length=nnz, fill=Int32(0))
        var c_data = List[Scalar[Self.dtype]](
            length=nnz, fill=Scalar[Self.dtype](0)
        )
        # Iterating rows in ascending order guarantees row indices per column
        # are already sorted!
        for r in range(self.nrows):
            for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
                var c = Int(h_idx[p])
                var dst = Int(cursor[c])
                row_idx[dst] = Int32(r)
                c_data[dst] = h_data[p]
                cursor[c] += Int32(1)

        return CSCMatrix[Self.dtype].from_host(
            self.nrows, self.ncols, c_data, row_idx, col_ptr, ctx
        )

    def transpose(self) raises -> Self:
        """Transpose CSR -> CSR (equivalent to reinterpreting CSC as CSR)."""
        var csc = self.tocsc()
        return Self(
            self.ncols,
            self.nrows,
            csc.data.copy(),
            csc.indices.copy(),
            csc.indptr.copy(),
        )

    def diagonal(self, k: Int = 0) raises -> Dynamic[Self.dtype, 1]:
        """Extract the `k`-th diagonal (`k=0` main, `k>0` super, `k<0` sub)."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var diag_len: Int
        if k >= 0:
            diag_len = min(self.nrows, self.ncols - k)
        else:
            diag_len = min(self.nrows + k, self.ncols)
        if diag_len < 0:
            diag_len = 0
        var out = List[Scalar[Self.dtype]](
            length=diag_len, fill=Scalar[Self.dtype](0)
        )
        for i in range(diag_len):
            var r = i if k >= 0 else i - k
            var target_c = Int32(i + k if k >= 0 else i)
            for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
                if h_idx[p] == target_c:
                    out[i] += h_data[p]
        return Dynamic[Self.dtype, 1](_dl1(diag_len), out^, ctx)

    def sort_indices(self) raises -> Self:
        """Return a CSR with column indices sorted ascending in every row."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        for r in range(self.nrows):
            _sort_row_pairs[Self.dtype](
                h_idx, h_data, Int(h_ptr[r]), Int(h_ptr[r + 1])
            )
        return Self.from_host(self.nrows, self.ncols, h_data, h_idx, h_ptr, ctx)

    def eliminate_zeros(
        self, tol: Scalar[Self.dtype] = Scalar[Self.dtype](0)
    ) raises -> Self:
        """Drop explicit zeros (entries with `|v| <= tol`)."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var out_ptr = List[Int32](length=self.nrows + 1, fill=Int32(0))
        var out_idx = List[Int32]()
        var out_val = List[Scalar[Self.dtype]]()
        for r in range(self.nrows):
            for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
                if _abs(h_data[p]) > tol:
                    out_idx.append(h_idx[p])
                    out_val.append(h_data[p])
            out_ptr[r + 1] = Int32(len(out_idx))
        return Self.from_host(
            self.nrows, self.ncols, out_val, out_idx, out_ptr, ctx
        )

    def scale(self, alpha: Scalar[Self.dtype]) raises -> Self:
        """Scalar multiplication `alpha * self`."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        for i in range(len(h_data)):
            h_data[i] *= alpha
        var d_t = Dynamic[Self.dtype, 1](_dl1(len(h_data)), h_data^, ctx)
        var idx = self.indices.copy()
        var ptr = self.indptr.copy()
        return Self(self.nrows, self.ncols, d_t^, idx^, ptr^)

    def add(self, other: Self) raises -> Self:
        """Sparse matrix addition `self + other`."""
        return _csr_linear_comb[Self.dtype](
            self, other, Scalar[Self.dtype](1), Scalar[Self.dtype](1)
        )

    def sub(self, other: Self) raises -> Self:
        """Sparse matrix subtraction `self - other`."""
        return _csr_linear_comb[Self.dtype](
            self, other, Scalar[Self.dtype](1), Scalar[Self.dtype](-1)
        )

    def __add__(self, other: Self) raises -> Self:
        return self.add(other)

    def __sub__(self, other: Self) raises -> Self:
        return self.sub(other)

    def __mul__(self, alpha: Scalar[Self.dtype]) raises -> Self:
        return self.scale(alpha)

    def matmul_csr(self, other: Self) raises -> Self:
        """Sparse-sparse matrix product `self @ other` via Gustavson's algorithm.
        """
        if self.ncols != other.nrows:
            raise Error(
                "CSRMatrix.matmul_csr: inner dimensions mismatch (",
                self.ncols,
                " vs ",
                other.nrows,
                ")",
            )
        var ctx = self.context()
        var a_data = self.data.to_host()
        var a_idx = self.indices.to_host()
        var a_ptr = self.indptr.to_host()
        var b_data = other.data.to_host()
        var b_idx = other.indices.to_host()
        var b_ptr = other.indptr.to_host()

        var m = self.nrows
        var n = other.ncols
        var marker = List[Int](length=n, fill=-1)
        var accum = List[Scalar[Self.dtype]](
            length=n, fill=Scalar[Self.dtype](0)
        )
        var row_cols = List[Int32]()

        var c_ptr = List[Int32](length=m + 1, fill=Int32(0))
        var c_idx = List[Int32]()
        var c_data = List[Scalar[Self.dtype]]()

        for i in range(m):
            row_cols.clear()
            for pa in range(Int(a_ptr[i]), Int(a_ptr[i + 1])):
                var k = Int(a_idx[pa])
                var aik = a_data[pa]
                for pb in range(Int(b_ptr[k]), Int(b_ptr[k + 1])):
                    var j = Int(b_idx[pb])
                    if marker[j] != i:
                        marker[j] = i
                        accum[j] = aik * b_data[pb]
                        row_cols.append(Int32(j))
                    else:
                        accum[j] += aik * b_data[pb]
            # Sort discovered columns for canonical CSR output.
            var n_row = len(row_cols)
            for a in range(1, n_row):
                var key = row_cols[a]
                var b = a - 1
                while b >= 0 and row_cols[b] > key:
                    row_cols[b + 1] = row_cols[b]
                    b -= 1
                row_cols[b + 1] = key
            for idx_pos in range(n_row):
                var j = Int(row_cols[idx_pos])
                var val = accum[j]
                if val != Scalar[Self.dtype](0):
                    c_idx.append(Int32(j))
                    c_data.append(val)
            c_ptr[i + 1] = Int32(len(c_idx))

        return Self.from_host(m, n, c_data, c_idx, c_ptr, ctx)


# ===========================================================================
# CSCMatrix (Compressed Sparse Column)
# ===========================================================================


struct CSCMatrix[dtype: DType](Movable):
    """Sparse matrix in Compressed Sparse Column (CSC) format.

    Column `j` occupies `indices[indptr[j] : indptr[j + 1]]` with values
    `data[indptr[j] : indptr[j + 1]]`.
    """

    var data: Dynamic[Self.dtype, 1]
    var indices: Dynamic[DType.int32, 1]
    var indptr: Dynamic[DType.int32, 1]
    var nrows: Int
    var ncols: Int

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var data: Dynamic[Self.dtype, 1],
        var indices: Dynamic[DType.int32, 1],
        var indptr: Dynamic[DType.int32, 1],
    ) raises:
        if nrows < 0 or ncols < 0:
            raise Error("CSCMatrix: dimensions must be non-negative")
        if data.size() != indices.size():
            raise Error("CSCMatrix: data and indices must have equal length")
        if indptr.size() != ncols + 1:
            raise Error("CSCMatrix: indptr must have length ncols + 1")
        self.nrows = nrows
        self.ncols = ncols
        self.data = data^
        self.indices = indices^
        self.indptr = indptr^

    @staticmethod
    def from_host(
        nrows: Int,
        ncols: Int,
        data: List[Scalar[Self.dtype]],
        indices: List[Int32],
        indptr: List[Int32],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Self:
        var nnz = len(data)
        if nnz != len(indices):
            raise Error("CSCMatrix.from_host: data and indices length mismatch")
        if len(indptr) != ncols + 1:
            raise Error(
                "CSCMatrix.from_host: indptr must have length ncols + 1"
            )
        var d_t = Dynamic[Self.dtype, 1](_dl1(nnz), data.copy(), ctx)
        var idx_t = Dynamic[DType.int32, 1](_dl1(nnz), indices.copy(), ctx)
        var ptr_t = Dynamic[DType.int32, 1](_dl1(ncols + 1), indptr.copy(), ctx)
        return Self(nrows, ncols, d_t^, idx_t^, ptr_t^)

    def nnz(self) -> Int:
        return self.data.size()

    def is_on_device(self) -> Bool:
        return not self.data.on_host()

    def context(self) raises -> DeviceContext.Unknown:
        return self.data.context()

    def to(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.to(ctx)
        var idx = self.indices.to(ctx)
        var ptr = self.indptr.to(ctx)
        return Self(self.nrows, self.ncols, d^, idx^, ptr^)

    def cpu(self) raises -> Self:
        return self.to(DeviceContext.cpu())

    def gpu(self, ctx: DeviceContext) raises -> Self:
        var d = self.data.gpu(ctx)
        var idx = self.indices.gpu(ctx)
        var ptr = self.indptr.gpu(ctx)
        return Self(self.nrows, self.ncols, d^, idx^, ptr^)

    def tocsr(self) raises -> CSRMatrix[Self.dtype]:
        """Convert CSC to canonical CSR (sorted column indices per row)."""
        var ctx = self.context()
        var h_data = self.data.to_host()
        var h_idx = self.indices.to_host()
        var h_ptr = self.indptr.to_host()
        var nnz = len(h_data)

        var row_ptr = List[Int32](length=self.nrows + 1, fill=Int32(0))
        for p in range(nnz):
            row_ptr[Int(h_idx[p]) + 1] += Int32(1)
        for r in range(self.nrows):
            row_ptr[r + 1] += row_ptr[r]

        var cursor = row_ptr.copy()
        var col_idx = List[Int32](length=nnz, fill=Int32(0))
        var r_data = List[Scalar[Self.dtype]](
            length=nnz, fill=Scalar[Self.dtype](0)
        )
        for c in range(self.ncols):
            for p in range(Int(h_ptr[c]), Int(h_ptr[c + 1])):
                var r = Int(h_idx[p])
                var dst = Int(cursor[r])
                col_idx[dst] = Int32(c)
                r_data[dst] = h_data[p]
                cursor[r] += Int32(1)

        return CSRMatrix[Self.dtype].from_host(
            self.nrows, self.ncols, r_data, col_idx, row_ptr, ctx
        )

    def tocoo(self) raises -> COOMatrix[Self.dtype]:
        return self.tocsr().tocoo()

    def todense(self) raises -> Dynamic[Self.dtype, 2]:
        return self.tocsr().todense()

    def transpose(self) raises -> Self:
        var csr = self.tocsr()
        return Self(
            self.ncols,
            self.nrows,
            csr.data.copy(),
            csr.indices.copy(),
            csr.indptr.copy(),
        )

    def diagonal(self, k: Int = 0) raises -> Dynamic[Self.dtype, 1]:
        return self.tocsr().diagonal(k)


# ===========================================================================
# Constructors: eye_sparse, diags_sparse, spdiags, random_sparse
# ===========================================================================


def eye_sparse[
    dtype: DType
](
    n: Int, ctx: DeviceContext.Optional = DeviceContext.NoneValue
) raises -> CSRMatrix[dtype]:
    """Sparse `n x n` identity matrix in CSR format."""
    var data = List[Scalar[dtype]](length=n, fill=Scalar[dtype](1))
    var indices = List[Int32](length=n, fill=Int32(0))
    var indptr = List[Int32](length=n + 1, fill=Int32(0))
    for i in range(n):
        indices[i] = Int32(i)
        indptr[i + 1] = Int32(i + 1)
    return CSRMatrix[dtype].from_host(n, n, data, indices, indptr, ctx)


def diags_sparse[
    dtype: DType
](
    values: List[Scalar[dtype]],
    offset: Int = 0,
    nrows: Int = -1,
    ncols: Int = -1,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> CSRMatrix[dtype]:
    """Construct a single-diagonal sparse matrix in CSR format."""
    var m = nrows if nrows >= 0 else len(values) + _abs_int(offset)
    var n = ncols if ncols >= 0 else m
    var r_list = List[Int32]()
    var c_list = List[Int32]()
    var v_list = List[Scalar[dtype]]()
    for i in range(len(values)):
        var r = i if offset >= 0 else i - offset
        var c = i + offset if offset >= 0 else i
        if r >= 0 and r < m and c >= 0 and c < n:
            r_list.append(Int32(r))
            c_list.append(Int32(c))
            v_list.append(values[i])
    return COOMatrix[dtype].from_host(m, n, v_list, r_list, c_list, ctx).tocsr()


def spdiags[
    dtype: DType
](
    diags: List[List[Scalar[dtype]]],
    offsets: List[Int],
    nrows: Int,
    ncols: Int,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> CSRMatrix[dtype]:
    """Construct a sparse matrix from multiple diagonals and offsets."""
    if len(diags) != len(offsets):
        raise Error("spdiags: diags and offsets must have the same length")
    var r_list = List[Int32]()
    var c_list = List[Int32]()
    var v_list = List[Scalar[dtype]]()
    for d in range(len(offsets)):
        var off = offsets[d]
        var diag = diags[d].copy()
        for i in range(len(diag)):
            var r = i if off >= 0 else i - off
            var c = i + off if off >= 0 else i
            if r >= 0 and r < nrows and c >= 0 and c < ncols:
                r_list.append(Int32(r))
                c_list.append(Int32(c))
                v_list.append(diag[i])
    return (
        COOMatrix[dtype]
        .from_host(nrows, ncols, v_list, r_list, c_list, ctx)
        .tocsr()
    )


def random_sparse[
    dtype: DType
](
    nrows: Int,
    ncols: Int,
    density: Float64 = 0.1,
    seed: UInt64 = 0,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> CSRMatrix[dtype]:
    """Generate a random sparse `CSRMatrix` with entries ~ Uniform(0, 1)."""
    if density < 0.0 or density > 1.0:
        raise Error("random_sparse: density must be in [0, 1]")
    var rng = Random(seed=seed)
    var r_list = List[Int32]()
    var c_list = List[Int32]()
    var v_list = List[Scalar[dtype]]()
    var step = max(1, Int(1.0 / max(density, 1e-9)))
    var total = nrows * ncols
    if density >= 0.05:
        for r in range(nrows):
            for c in range(ncols):
                var u = rng.step_uniform()[0].cast[DType.float64]()
                if u < density:
                    var val = rng.step_uniform()[0].cast[dtype]()
                    r_list.append(Int32(r))
                    c_list.append(Int32(c))
                    v_list.append(val)
    else:
        var target_nnz = max(1, Int(Float64(total) * density))
        _ = step
        for _ in range(target_nnz):
            var ur = rng.step_uniform()[0].cast[DType.float64]()
            var uc = rng.step_uniform()[0].cast[DType.float64]()
            var r = min(nrows - 1, Int(ur * Float64(nrows)))
            var c = min(ncols - 1, Int(uc * Float64(ncols)))
            var val = rng.step_uniform()[0].cast[dtype]()
            r_list.append(Int32(r))
            c_list.append(Int32(c))
            v_list.append(val)
    return (
        COOMatrix[dtype]
        .from_host(nrows, ncols, v_list, r_list, c_list, ctx)
        .tocsr()
    )


# ===========================================================================
# Internal helpers
# ===========================================================================


def _abs_int(x: Int) -> Int:
    return -x if x < 0 else x


def _sort_row_pairs[
    dtype: DType
](mut cols: List[Int32], mut vals: List[Scalar[dtype]], start: Int, end: Int,):
    """Insertion sort for `(col, val)` pairs within `[start, end)`."""
    for i in range(start + 1, end):
        var key_c = cols[i]
        var key_v = vals[i]
        var j = i - 1
        while j >= start and cols[j] > key_c:
            cols[j + 1] = cols[j]
            vals[j + 1] = vals[j]
            j -= 1
        cols[j + 1] = key_c
        vals[j + 1] = key_v


def _csr_linear_comb[
    dtype: DType
](
    a: CSRMatrix[dtype],
    b: CSRMatrix[dtype],
    alpha: Scalar[dtype],
    beta: Scalar[dtype],
) raises -> CSRMatrix[dtype]:
    if a.nrows != b.nrows or a.ncols != b.ncols:
        raise Error("CSRMatrix: shape mismatch in sparse linear combination")
    var ctx = a.context()
    var a_s = a.sort_indices()
    var b_s = b.sort_indices()
    var ad = a_s.data.to_host()
    var ai = a_s.indices.to_host()
    var ap = a_s.indptr.to_host()
    var bd = b_s.data.to_host()
    var bi = b_s.indices.to_host()
    var bp = b_s.indptr.to_host()

    var c_ptr = List[Int32](length=a.nrows + 1, fill=Int32(0))
    var c_idx = List[Int32]()
    var c_val = List[Scalar[dtype]]()

    for r in range(a.nrows):
        var pa = Int(ap[r])
        var ea = Int(ap[r + 1])
        var pb = Int(bp[r])
        var eb = Int(bp[r + 1])
        while pa < ea and pb < eb:
            var ca = ai[pa]
            var cb = bi[pb]
            if ca < cb:
                var v = alpha * ad[pa]
                if v != Scalar[dtype](0):
                    c_idx.append(ca)
                    c_val.append(v)
                pa += 1
            elif cb < ca:
                var v = beta * bd[pb]
                if v != Scalar[dtype](0):
                    c_idx.append(cb)
                    c_val.append(v)
                pb += 1
            else:
                var v = alpha * ad[pa] + beta * bd[pb]
                if v != Scalar[dtype](0):
                    c_idx.append(ca)
                    c_val.append(v)
                pa += 1
                pb += 1
        while pa < ea:
            var v = alpha * ad[pa]
            if v != Scalar[dtype](0):
                c_idx.append(ai[pa])
                c_val.append(v)
            pa += 1
        while pb < eb:
            var v = beta * bd[pb]
            if v != Scalar[dtype](0):
                c_idx.append(bi[pb])
                c_val.append(v)
            pb += 1
        c_ptr[r + 1] = Int32(len(c_idx))

    return CSRMatrix[dtype].from_host(
        a.nrows, a.ncols, c_val, c_idx, c_ptr, ctx
    )
