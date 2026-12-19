"""Sparse matrix formats (`CSRMatrix`, `CSCMatrix`, `COOMatrix`) and CPU/GPU
sparse operations (`spmv`, `spmv_into`, `spmm`, `spsolve_triangular`).

Follows `scipy.sparse` naming and semantics, backed by MAX `Dynamic` `Tensor`s
so every sparse matrix lives natively on either CPU or GPU.
"""

from .formats import (
    COOMatrix,
    CSCMatrix,
    CSRMatrix,
    diags_sparse,
    eye_sparse,
    random_sparse,
    spdiags,
)
from .ops import spmm, spmv, spmv_into, spsolve_triangular
