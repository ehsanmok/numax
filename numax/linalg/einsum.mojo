"""Einstein summation (`einsum`) and contraction path planning (`einsum_path`)
lowered to MAX's `linalg.matmul` and `linalg.bmm.batched_matmul`.

Supports both compile-time subscript strings (`einsum["ij,jk->ik"](a, b)`)
and runtime strings (`einsum("ij,jk->ik", a, b)`), explicit `->` and implicit
NumPy output ordering, repeated indices (traces `"ii->"`, diagonals `"ii->i"`),
transposes, reductions, outer/inner products, batched matrix multiplies
(`"bij,bjk->bik"`), multi-axis tensor contractions (`"ijkl,klmn->ijmn"`), and
ellipsis (`"...ij,...jk->...ik"`).

Binary contractions lower into permutation + reshape + MAX `linalg.matmul`
(or `linalg.bmm.batched_matmul` when batch axes are present), automatically
inheriting CPU BLAS and GPU Tensor-Core dispatch via residency-aware auto-GPU.
"""

from layout import row_major
from linalg.bmm import batched_matmul as _max_batched_matmul
from linalg.matmul import matmul as _max_matmul
from max.gpu.host import DeviceContext

from numax.core._drive import _can_auto_gpu
from numax.core.tensor import Dynamic, _dyn_shape_from
from numax.core.tensorlike import TensorLike
from numax.linalg.blas import matmul as _dense_matmul
from numax.linalg.common import _mut_view, _mut_view_as


# ===========================================================================
# Subscript parsing & ellipsis expansion
# ===========================================================================


struct _ParsedEinsum(Movable):
    var inputs: List[List[Int]]  # label ID per axis per operand
    var output: List[Int]  # label ID per output axis

    def __init__(out self, var inputs: List[List[Int]], var output: List[Int]):
        self.inputs = inputs^
        self.output = output^


def _expand_ellipsis(raw: String, rank: Int, ell_rank: Int) raises -> List[Int]:
    """Expand a single operand/output subscript string into integer label IDs.

    ASCII letters use their byte value (65..122); ellipsis dimensions use
    synthetic negative IDs `-1, -2, ..., -ell_rank` so they never collide with
    named letter indices.
    """
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var out = List[Int]()
    var saw_ell = False
    var i = 0
    while i < n:
        var ch = Int(bytes[i])
        if ch == ord(" ") or ch == ord("\t"):
            i += 1
            continue
        if ch == ord("."):
            if (
                i + 2 >= n
                or Int(bytes[i + 1]) != ord(".")
                or Int(bytes[i + 2]) != ord(".")
            ):
                raise Error("einsum: malformed ellipsis in subscript string")
            if saw_ell:
                raise Error("einsum: multiple ellipses in one operand")
            saw_ell = True
            for e in range(ell_rank):
                out.append(-(e + 1))
            i += 3
            continue
        if (ch >= ord("a") and ch <= ord("z")) or (
            ch >= ord("A") and ch <= ord("Z")
        ):
            out.append(ch)
            i += 1
            continue
        raise Error("einsum: invalid character in subscript string")

    if rank >= 0 and len(out) != rank:
        raise Error(
            "einsum: operand rank (",
            rank,
            ") does not match subscript count (",
            len(out),
            ")",
        )
    return out^


def _count_named_chars(raw: String) raises -> Tuple[Int, Bool]:
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var count = 0
    var has_ell = False
    var i = 0
    while i < n:
        var ch = Int(bytes[i])
        if ch == ord(" ") or ch == ord("\t"):
            i += 1
            continue
        if ch == ord("."):
            if (
                i + 2 >= n
                or Int(bytes[i + 1]) != ord(".")
                or Int(bytes[i + 2]) != ord(".")
            ):
                raise Error("einsum: malformed ellipsis")
            has_ell = True
            i += 3
            continue
        count += 1
        i += 1
    return (count, has_ell)


def _split_subscripts(
    subscripts: String, ranks: List[Int]
) raises -> _ParsedEinsum:
    """Parse `"lhs->rhs"` or implicit `"lhs"` with full ellipsis support."""
    var arrow_opt = subscripts.find("->")
    var lhs: String
    var has_arrow = arrow_opt is not None
    var rhs = String("")
    if has_arrow:
        var arrow_pos = arrow_opt.value()
        lhs = String(subscripts[byte=0:arrow_pos])
        rhs = String(
            subscripts[byte = arrow_pos + 2 : subscripts.byte_length()]
        )
    else:
        lhs = subscripts

    # Split lhs on ','
    var raw_inputs = List[String]()
    var bytes = lhs.as_bytes()
    var start = 0
    for i in range(len(bytes)):
        if Int(bytes[i]) == ord(","):
            raw_inputs.append(String(lhs[byte=start:i]))
            start = i + 1
    raw_inputs.append(String(lhs[byte = start : len(bytes)]))

    if len(raw_inputs) != len(ranks):
        raise Error(
            "einsum: expected ",
            len(raw_inputs),
            " operands from subscript string, got ",
            len(ranks),
        )

    # Determine ellipsis rank across all operands.
    var ell_rank = 0
    for k in range(len(raw_inputs)):
        var info = _count_named_chars(raw_inputs[k])
        if info[1]:
            var need = ranks[k] - info[0]
            if need < 0:
                raise Error(
                    "einsum: operand has too few dimensions for subscripts"
                )
            if need > ell_rank:
                ell_rank = need

    var parsed_inputs = List[List[Int]](capacity=len(raw_inputs))
    for k in range(len(raw_inputs)):
        parsed_inputs.append(
            _expand_ellipsis(raw_inputs[k], ranks[k], ell_rank)
        )

    var parsed_output = List[Int]()
    if has_arrow:
        parsed_output = _expand_ellipsis(rhs, -1, ell_rank)
    else:
        # Implicit NumPy rule: ellipsis dims first, then unique labels that
        # appear exactly once across all inputs in alphabetical order.
        for e in range(ell_rank):
            parsed_output.append(-(e + 1))
        var counts = List[Int](length=128, fill=0)
        for k in range(len(parsed_inputs)):
            for j in range(len(parsed_inputs[k])):
                var lbl = parsed_inputs[k][j]
                if lbl >= 0 and lbl < 128:
                    counts[lbl] += 1
        for c in range(128):
            if counts[c] == 1:
                parsed_output.append(c)

    return _ParsedEinsum(parsed_inputs^, parsed_output^)


# ===========================================================================
# Contraction path planner (`einsum_path`)
# ===========================================================================


struct EinsumPath(Movable):
    """Planned pairwise contraction sequence and FLOP estimates from `einsum_path`.
    """

    var contractions: List[Tuple[Int, Int]]
    var flop_count: Int
    var naive_flops: Int

    def __init__(
        out self,
        var contractions: List[Tuple[Int, Int]],
        flop_count: Int,
        naive_flops: Int,
    ):
        self.contractions = contractions^
        self.flop_count = flop_count
        self.naive_flops = naive_flops


def _label_in(lbl: Int, lst: List[Int]) -> Bool:
    for i in range(len(lst)):
        if lst[i] == lbl:
            return True
    return False


def _unique_union(a: List[Int], b: List[Int]) -> List[Int]:
    var out = List[Int]()
    for i in range(len(a)):
        if not _label_in(a[i], out):
            out.append(a[i])
    for i in range(len(b)):
        if not _label_in(b[i], out):
            out.append(b[i])
    return out^


def _get_dim(lbl: Int, dim_keys: List[Int], dim_vals: List[Int]) -> Int:
    for i in range(len(dim_keys)):
        if dim_keys[i] == lbl:
            return dim_vals[i]
    return 1


def einsum_path(
    subscripts: String, shapes: List[List[Int]]
) raises -> EinsumPath:
    """Greedy minimum-FLOP contraction path planner for N-operand `einsum`.

    Returns the sequence of pairwise operand indices to contract (referencing
    the active list after each contraction removes `(i, j)` and appends the
    intermediate), together with planned and naive FLOP estimates.
    """
    var n_ops = len(shapes)
    var ranks = List[Int](capacity=n_ops)
    for k in range(n_ops):
        ranks.append(len(shapes[k]))
    var parsed = _split_subscripts(subscripts, ranks)

    # Map each label to its extent
    var dim_keys = List[Int]()
    var dim_vals = List[Int]()
    for k in range(n_ops):
        for j in range(len(parsed.inputs[k])):
            var lbl = parsed.inputs[k][j]
            var ext = shapes[k][j]
            var found = False
            for idx in range(len(dim_keys)):
                if dim_keys[idx] == lbl:
                    if dim_vals[idx] != ext:
                        raise Error("einsum_path: mismatched extents for label")
                    found = True
                    break
            if not found:
                dim_keys.append(lbl)
                dim_vals.append(ext)

    # Naive cost: product of all distinct label extents * n_ops
    var naive_flops = n_ops
    for i in range(len(dim_vals)):
        naive_flops *= dim_vals[i]

    var active = List[List[Int]](capacity=n_ops)
    for k in range(n_ops):
        active.append(parsed.inputs[k].copy())

    var contractions = List[Tuple[Int, Int]]()
    var total_flops = 0

    while len(active) > 1:
        var m = len(active)
        var best_i = 0
        var best_j = 1
        var best_cost = -1
        var best_out = List[Int]()

        for i in range(m):
            for j in range(i + 1, m):
                var u = _unique_union(active[i], active[j])
                var cost = 2
                for idx in range(len(u)):
                    cost *= _get_dim(u[idx], dim_keys, dim_vals)

                # Labels kept after contracting (i, j): those appearing in output
                # or in any remaining operand r != i, j.
                var kept = List[Int]()
                for idx in range(len(u)):
                    var lbl = u[idx]
                    var keep = _label_in(lbl, parsed.output)
                    if not keep:
                        for r in range(m):
                            if r != i and r != j and _label_in(lbl, active[r]):
                                keep = True
                                break
                    if keep:
                        kept.append(lbl)

                if best_cost < 0 or cost < best_cost:
                    best_cost = cost
                    best_i = i
                    best_j = j
                    best_out = kept^

        contractions.append((best_i, best_j))
        total_flops += best_cost
        # Build next active list (drop best_i and best_j, append best_out)
        var next_active = List[List[Int]](capacity=m - 1)
        for r in range(m):
            if r != best_i and r != best_j:
                next_active.append(active[r].copy())
        next_active.append(best_out^)
        active = next_active^

    return EinsumPath(contractions^, total_flops, naive_flops)


# ===========================================================================
# Low-level shape / stride / permutation / GEMM lowering helpers
# ===========================================================================


def _shape_of[T: TensorLike](a: T) raises -> List[Int]:
    var s = List[Int](capacity=T.rank)
    for i in range(T.rank):
        s.append(a.dim_at(i))
    return s^


def _strides_of(shape: List[Int]) -> List[Int]:
    var r = len(shape)
    var st = List[Int](length=r, fill=1)
    for i in range(r - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return st^


def _is_identity_perm(perm: List[Int]) -> Bool:
    for i in range(len(perm)):
        if perm[i] != i:
            return False
    return True


def _permute_host[
    dtype: DType
](src: List[Scalar[dtype]], shape: List[Int], perm: List[Int]) -> List[
    Scalar[dtype]
]:
    """Permute an N-D row-major buffer by `perm` (identity returns a copy)."""
    if _is_identity_perm(perm):
        return src.copy()
    var r = len(shape)
    var total = len(src)
    var src_st = _strides_of(shape)
    var dst_shape = List[Int](capacity=r)
    for i in range(r):
        dst_shape.append(shape[perm[i]])
    var dst_st = _strides_of(dst_shape)
    var out = List[Scalar[dtype]](length=total, fill=Scalar[dtype](0))
    for flat in range(total):
        var rem = flat
        var src_off = 0
        for d in range(r):
            var coord = rem // dst_st[d]
            rem = rem % dst_st[d]
            src_off += coord * src_st[perm[d]]
        out[flat] = src[src_off]
    return out^


def _has_duplicate(lst: List[Int]) -> Bool:
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if lst[i] == lst[j]:
                return True
    return False


def _index_of(lbl: Int, lst: List[Int]) -> Int:
    for i in range(len(lst)):
        if lst[i] == lbl:
            return i
    return -1


def _gemm_tensor[
    A: TensorLike, B: TensorLike
](a: A, b: B) raises -> Dynamic[A.dtype, 2] where (
    A.rank == 2 and B.rank == 2 and B.dtype == A.dtype
):
    """Zero-copy 2D GEMM via MAX `linalg.matmul` on CPU or GPU."""
    var ctx = a.context()
    var m = a.dim_at(0)
    var n = b.dim_at(1)
    var dims = List[Int]()
    dims.append(m)
    dims.append(n)
    var c = Dynamic[A.dtype, 2]._uninitialized(
        ctx, row_major(_dyn_shape_from[2](dims))
    )
    var cv = c.tile()

    comptime if _can_auto_gpu[A.dtype]():
        if not a.on_host() and not b.on_host():
            _max_matmul(
                cv,
                _mut_view(a),
                _mut_view_as[A.dtype](b),
                Optional(rebind_var[DeviceContext[]](ctx)),
            )
            ctx.synchronize()
            return c^

    _max_matmul(
        cv,
        _mut_view(a),
        _mut_view_as[A.dtype](b),
        Optional(rebind_var[DeviceContext.CPU](ctx)),
    )
    ctx.synchronize()
    return c^


def _batched_gemm_tensor[
    A: TensorLike, B: TensorLike
](a: A, b: B) raises -> Dynamic[A.dtype, 3] where (
    A.rank == 3 and B.rank == 3 and B.dtype == A.dtype
):
    """Zero-copy 3D batched GEMM via MAX `linalg.bmm.batched_matmul`."""
    var ctx = a.context()
    var batch = a.dim_at(0)
    var m = a.dim_at(1)
    var n = b.dim_at(2)
    var dims = List[Int]()
    dims.append(batch)
    dims.append(m)
    dims.append(n)
    var c = Dynamic[A.dtype, 3]._uninitialized(
        ctx, row_major(_dyn_shape_from[3](dims))
    )
    var cv = c.tile()

    comptime if _can_auto_gpu[A.dtype]():
        if not a.on_host() and not b.on_host():
            _max_batched_matmul(
                cv,
                _mut_view(a),
                _mut_view_as[A.dtype](b),
                context=Optional(rebind_var[DeviceContext[]](ctx)),
            )
            ctx.synchronize()
            return c^

    _max_batched_matmul(
        cv,
        _mut_view(a),
        _mut_view_as[A.dtype](b),
        context=Optional(rebind_var[DeviceContext.CPU](ctx)),
    )
    ctx.synchronize()
    return c^


def _batched_gemm_dyn[
    dtype: DType
](a: Dynamic[dtype, 3], b: Dynamic[dtype, 3]) raises -> Dynamic[dtype, 3]:
    """Run MAX's `linalg.bmm.batched_matmul` on dynamic 3D tensors (CPU or GPU).
    """
    return _batched_gemm_tensor(a, b)


def _contract_two_flat[
    dtype: DType
](
    a_data: List[Scalar[dtype]],
    a_shape: List[Int],
    a_labels: List[Int],
    b_data: List[Scalar[dtype]],
    b_shape: List[Int],
    b_labels: List[Int],
    out_labels: List[Int],
    ctx: DeviceContext.Unknown,
    on_device: Bool,
) raises -> Tuple[List[Scalar[dtype]], List[Int]]:
    """Core binary einsum contraction lowered to MAX `matmul` / `batched_matmul`.
    """
    # Validate shared label extents
    var dim_keys = List[Int]()
    var dim_vals = List[Int]()
    for i in range(len(a_labels)):
        var lbl = a_labels[i]
        var idx = _index_of(lbl, dim_keys)
        if idx < 0:
            dim_keys.append(lbl)
            dim_vals.append(a_shape[i])
        elif dim_vals[idx] != a_shape[i]:
            raise Error("einsum: mismatched extents on repeated index in A")
    for i in range(len(b_labels)):
        var lbl = b_labels[i]
        var idx = _index_of(lbl, dim_keys)
        if idx < 0:
            dim_keys.append(lbl)
            dim_vals.append(b_shape[i])
        elif dim_vals[idx] != b_shape[i]:
            raise Error("einsum: mismatched extents between A and B")

    var out_shape = List[Int](capacity=len(out_labels))
    for i in range(len(out_labels)):
        out_shape.append(_get_dim(out_labels[i], dim_keys, dim_vals))

    # Fast GEMM / Batched-GEMM lowering whenever neither operand repeats an
    # index AND every index in A or B is either batch, free_a, free_b, or
    # contract (no single-operand-only summed index).
    var can_gemm = (
        not _has_duplicate(a_labels)
        and not _has_duplicate(b_labels)
        and not _has_duplicate(out_labels)
    )
    var batch_lbls = List[Int]()
    var free_a_lbls = List[Int]()
    var free_b_lbls = List[Int]()
    var contract_lbls = List[Int]()

    if can_gemm:
        for i in range(len(a_labels)):
            var lbl = a_labels[i]
            var in_b = _label_in(lbl, b_labels)
            var in_out = _label_in(lbl, out_labels)
            if in_b and in_out:
                batch_lbls.append(lbl)
            elif in_b and not in_out:
                contract_lbls.append(lbl)
            elif not in_b and in_out:
                free_a_lbls.append(lbl)
            else:
                # Index appears ONLY in A and NOT in B or output -> reduce A first
                can_gemm = False
                break
        if can_gemm:
            for i in range(len(b_labels)):
                var lbl = b_labels[i]
                var in_a = _label_in(lbl, a_labels)
                var in_out = _label_in(lbl, out_labels)
                if not in_a and in_out:
                    free_b_lbls.append(lbl)
                elif not in_a and not in_out:
                    can_gemm = False
                    break

    if can_gemm:
        # Build permutations:
        #   A -> (batch..., free_a..., contract...) reshaped to (B, M, K)
        #   B -> (batch..., contract..., free_b...) reshaped to (B, K, N)
        var perm_a = List[Int]()
        var perm_b = List[Int]()
        var b_sz = 1
        var m_sz = 1
        var k_sz = 1
        var n_sz = 1

        for i in range(len(batch_lbls)):
            perm_a.append(_index_of(batch_lbls[i], a_labels))
            perm_b.append(_index_of(batch_lbls[i], b_labels))
            b_sz *= _get_dim(batch_lbls[i], dim_keys, dim_vals)
        for i in range(len(free_a_lbls)):
            perm_a.append(_index_of(free_a_lbls[i], a_labels))
            m_sz *= _get_dim(free_a_lbls[i], dim_keys, dim_vals)
        for i in range(len(contract_lbls)):
            perm_a.append(_index_of(contract_lbls[i], a_labels))
            perm_b.append(_index_of(contract_lbls[i], b_labels))
            k_sz *= _get_dim(contract_lbls[i], dim_keys, dim_vals)
        for i in range(len(free_b_lbls)):
            perm_b.append(_index_of(free_b_lbls[i], b_labels))
            n_sz *= _get_dim(free_b_lbls[i], dim_keys, dim_vals)

        var a_perm = _permute_host[dtype](a_data, a_shape, perm_a)
        var b_perm = _permute_host[dtype](b_data, b_shape, perm_b)

        var c_flat: List[Scalar[dtype]]
        if b_sz == 1:
            var a_dims = List[Int]()
            a_dims.append(m_sz)
            a_dims.append(k_sz)
            var b_dims = List[Int]()
            b_dims.append(k_sz)
            b_dims.append(n_sz)
            var a_mat = Dynamic[dtype, 2](
                row_major(_dyn_shape_from[2](a_dims)), a_perm^, ctx
            )
            var b_mat = Dynamic[dtype, 2](
                row_major(_dyn_shape_from[2](b_dims)), b_perm^, ctx
            )
            var c_mat = _dense_matmul(a_mat, b_mat)
            c_flat = c_mat.to_host()
        else:
            var a_dims = List[Int]()
            a_dims.append(b_sz)
            a_dims.append(m_sz)
            a_dims.append(k_sz)
            var b_dims = List[Int]()
            b_dims.append(b_sz)
            b_dims.append(k_sz)
            b_dims.append(n_sz)
            var a_3d = Dynamic[dtype, 3](
                row_major(_dyn_shape_from[3](a_dims)), a_perm^, ctx
            )
            var b_3d = Dynamic[dtype, 3](
                row_major(_dyn_shape_from[3](b_dims)), b_perm^, ctx
            )
            var c_3d = _batched_gemm_dyn[dtype](a_3d, b_3d)
            c_flat = c_3d.to_host()

        # Permute from (batch..., free_a..., free_b...) to requested out_labels
        var cur_labels = List[Int]()
        var cur_shape = List[Int]()
        for i in range(len(batch_lbls)):
            cur_labels.append(batch_lbls[i])
            cur_shape.append(_get_dim(batch_lbls[i], dim_keys, dim_vals))
        for i in range(len(free_a_lbls)):
            cur_labels.append(free_a_lbls[i])
            cur_shape.append(_get_dim(free_a_lbls[i], dim_keys, dim_vals))
        for i in range(len(free_b_lbls)):
            cur_labels.append(free_b_lbls[i])
            cur_shape.append(_get_dim(free_b_lbls[i], dim_keys, dim_vals))

        var perm_out = List[Int](capacity=len(out_labels))
        for i in range(len(out_labels)):
            perm_out.append(_index_of(out_labels[i], cur_labels))
        var final_data = _permute_host[dtype](c_flat, cur_shape, perm_out)
        _ = on_device
        return (final_data^, out_shape^)

    # General exact multi-index contraction fallback (handles repeated indices
    # like "ii,ij->j" or single-operand reductions like "ij,k->j").
    var all_lbls = dim_keys.copy()
    var all_dims = dim_vals.copy()
    var n_all = len(all_lbls)
    var a_st = _strides_of(a_shape)
    var b_st = _strides_of(b_shape)
    var o_st = _strides_of(out_shape)

    var out_size = 1
    for i in range(len(out_shape)):
        out_size *= out_shape[i]
    var out_buf = List[Scalar[dtype]](length=out_size, fill=Scalar[dtype](0))

    var total_iter = 1
    for i in range(n_all):
        total_iter *= all_dims[i]
    var all_st = _strides_of(all_dims)

    var a_map = List[Int](capacity=len(a_labels))
    for i in range(len(a_labels)):
        a_map.append(_index_of(a_labels[i], all_lbls))
    var b_map = List[Int](capacity=len(b_labels))
    for i in range(len(b_labels)):
        b_map.append(_index_of(b_labels[i], all_lbls))
    var o_map = List[Int](capacity=len(out_labels))
    for i in range(len(out_labels)):
        o_map.append(_index_of(out_labels[i], all_lbls))

    var coords = List[Int](length=n_all, fill=0)
    for it in range(total_iter):
        var rem = it
        for d in range(n_all):
            coords[d] = rem // all_st[d]
            rem = rem % all_st[d]
        var a_off = 0
        for i in range(len(a_map)):
            a_off += coords[a_map[i]] * a_st[i]
        var b_off = 0
        for i in range(len(b_map)):
            b_off += coords[b_map[i]] * b_st[i]
        var o_off = 0
        for i in range(len(o_map)):
            o_off += coords[o_map[i]] * o_st[i]
        out_buf[o_off] += a_data[a_off] * b_data[b_off]

    return (out_buf^, out_shape^)


# ===========================================================================
# Public `einsum` overloads (unary, binary, ternary; comptime + runtime)
# ===========================================================================


def _unary_einsum_impl[
    out_rank: Int, A: TensorLike
](subscripts: String, a: A) raises -> Dynamic[A.dtype, out_rank]:
    var ctx = a.context()
    var a_shape = _shape_of(a)
    var ranks = List[Int]()
    ranks.append(A.rank)
    var parsed = _split_subscripts(subscripts, ranks)
    var a_lbls = parsed.inputs[0].copy()
    var out_lbls = parsed.output.copy()

    if len(out_lbls) != out_rank and not (out_rank == 1 and len(out_lbls) == 0):
        raise Error(
            "einsum: output rank mismatch (requested ",
            out_rank,
            ", subscript produces ",
            len(out_lbls),
            ")",
        )

    var dim_keys = List[Int]()
    var dim_vals = List[Int]()
    for i in range(len(a_lbls)):
        var idx = _index_of(a_lbls[i], dim_keys)
        if idx < 0:
            dim_keys.append(a_lbls[i])
            dim_vals.append(a_shape[i])
        elif dim_vals[idx] != a_shape[i]:
            raise Error("einsum: mismatched diagonal extents")

    var out_shape = List[Int]()
    if len(out_lbls) == 0:
        out_shape.append(1)
    else:
        for i in range(len(out_lbls)):
            out_shape.append(_get_dim(out_lbls[i], dim_keys, dim_vals))

    var a_host = a.to_host()
    var a_st = _strides_of(a_shape)
    var o_st = _strides_of(out_shape)
    var out_size = 1
    for i in range(len(out_shape)):
        out_size *= out_shape[i]
    var out_buf = List[Scalar[A.dtype]](
        length=out_size, fill=Scalar[A.dtype](0)
    )

    var n_all = len(dim_keys)
    var total_iter = 1
    for i in range(n_all):
        total_iter *= dim_vals[i]
    var all_st = _strides_of(dim_vals)
    var a_map = List[Int](capacity=len(a_lbls))
    for i in range(len(a_lbls)):
        a_map.append(_index_of(a_lbls[i], dim_keys))
    var o_map = List[Int](capacity=len(out_lbls))
    for i in range(len(out_lbls)):
        o_map.append(_index_of(out_lbls[i], dim_keys))

    var coords = List[Int](length=n_all, fill=0)
    for it in range(total_iter):
        var rem = it
        for d in range(n_all):
            coords[d] = rem // all_st[d]
            rem = rem % all_st[d]
        var a_off = 0
        for i in range(len(a_map)):
            a_off += coords[a_map[i]] * a_st[i]
        var o_off = 0
        for i in range(len(o_map)):
            o_off += coords[o_map[i]] * o_st[i]
        out_buf[o_off] += a_host[a_off]

    return Dynamic[A.dtype, out_rank](
        row_major(_dyn_shape_from[out_rank](out_shape)), out_buf^, ctx
    )


def _binary_einsum_impl[
    out_rank: Int, A: TensorLike, B: TensorLike
](subscripts: String, a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype
):
    var ctx = a.context()
    var a_shape = _shape_of(a)
    var b_shape = _shape_of(b)
    var ranks = List[Int]()
    ranks.append(A.rank)
    ranks.append(B.rank)
    var parsed = _split_subscripts(subscripts, ranks)
    var out_lbls = parsed.output.copy()

    if len(out_lbls) != out_rank and not (out_rank == 1 and len(out_lbls) == 0):
        raise Error(
            "einsum: output rank mismatch (requested ",
            out_rank,
            ", subscript produces ",
            len(out_lbls),
            ")",
        )

    # Zero-copy fast path for direct 2D GEMM ("ij,jk->ik") on CPU or GPU.
    comptime if A.rank == 2 and B.rank == 2 and out_rank == 2:
        if (
            len(out_lbls) == 2
            and parsed.inputs[0][0] == out_lbls[0]
            and parsed.inputs[0][1] == parsed.inputs[1][0]
            and parsed.inputs[1][1] == out_lbls[1]
            and parsed.inputs[0][0] != parsed.inputs[0][1]
            and parsed.inputs[1][0] != parsed.inputs[1][1]
            and a_shape[1] == b_shape[0]
        ):
            var c_mat = _gemm_tensor(a, b)
            return rebind_var[Dynamic[A.dtype, out_rank]](c_mat^)

    # Zero-copy fast path for direct 3D batched GEMM ("bij,bjk->bik").
    comptime if A.rank == 3 and B.rank == 3 and out_rank == 3:
        if (
            len(out_lbls) == 3
            and parsed.inputs[0][0] == parsed.inputs[1][0]
            and parsed.inputs[0][0] == out_lbls[0]
            and parsed.inputs[0][1] == out_lbls[1]
            and parsed.inputs[0][2] == parsed.inputs[1][1]
            and parsed.inputs[1][2] == out_lbls[2]
            and parsed.inputs[0][0] != parsed.inputs[0][1]
            and parsed.inputs[0][0] != parsed.inputs[0][2]
            and parsed.inputs[0][1] != parsed.inputs[0][2]
            and parsed.inputs[1][0] != parsed.inputs[1][2]
            and parsed.inputs[1][1] != parsed.inputs[1][2]
            and a_shape[0] == b_shape[0]
            and a_shape[2] == b_shape[1]
        ):
            var c_bmm = _batched_gemm_tensor(a, b)
            return rebind_var[Dynamic[A.dtype, out_rank]](c_bmm^)

    var a_h = a.to_host()
    var b_raw = b.to_host()
    var b_h = List[Scalar[A.dtype]](capacity=len(b_raw))
    for i in range(len(b_raw)):
        b_h.append(b_raw[i].cast[A.dtype]())

    var res = _contract_two_flat[A.dtype](
        a_h,
        a_shape,
        parsed.inputs[0],
        b_h,
        b_shape,
        parsed.inputs[1],
        out_lbls,
        ctx,
        not a.on_host(),
    )
    var res_data = res[0].copy()
    var res_shape = res[1].copy()
    if len(res_shape) == 0:
        res_shape.append(1)
    return Dynamic[A.dtype, out_rank](
        row_major(_dyn_shape_from[out_rank](res_shape)), res_data^, ctx
    )


def _ternary_einsum_impl[
    out_rank: Int, A: TensorLike, B: TensorLike, C: TensorLike
](subscripts: String, a: A, b: B, c: C) raises -> Dynamic[
    A.dtype, out_rank
] where (B.dtype == A.dtype and C.dtype == A.dtype):
    """3-operand einsum using `einsum_path` to pick the cheapest contraction pair.
    """
    var ctx = a.context()
    var shapes = List[List[Int]]()
    shapes.append(_shape_of(a))
    shapes.append(_shape_of(b))
    shapes.append(_shape_of(c))
    var ranks = List[Int]()
    ranks.append(A.rank)
    ranks.append(B.rank)
    ranks.append(C.rank)

    var parsed = _split_subscripts(subscripts, ranks)
    var path = einsum_path(subscripts, shapes)

    var bufs = List[List[Scalar[A.dtype]]]()
    bufs.append(a.to_host())
    var b_raw = b.to_host()
    var b_h = List[Scalar[A.dtype]](capacity=len(b_raw))
    for i in range(len(b_raw)):
        b_h.append(b_raw[i].cast[A.dtype]())
    bufs.append(b_h^)
    var c_raw = c.to_host()
    var c_h = List[Scalar[A.dtype]](capacity=len(c_raw))
    for i in range(len(c_raw)):
        c_h.append(c_raw[i].cast[A.dtype]())
    bufs.append(c_h^)

    var lbls = List[List[Int]]()
    for k in range(3):
        lbls.append(parsed.inputs[k].copy())

    var pair0 = path.contractions[0]
    var i0 = pair0[0]
    var j0 = pair0[1]
    var rem_idx = 3 - i0 - j0

    # Intermediate output labels: those in final output or in the remaining operand
    var u0 = _unique_union(lbls[i0], lbls[j0])
    var mid_lbls = List[Int]()
    for idx in range(len(u0)):
        var l = u0[idx]
        if _label_in(l, parsed.output) or _label_in(l, lbls[rem_idx]):
            mid_lbls.append(l)

    var mid = _contract_two_flat[A.dtype](
        bufs[i0],
        shapes[i0],
        lbls[i0],
        bufs[j0],
        shapes[j0],
        lbls[j0],
        mid_lbls,
        ctx,
        not a.on_host(),
    )
    var fin = _contract_two_flat[A.dtype](
        bufs[rem_idx],
        shapes[rem_idx],
        lbls[rem_idx],
        mid[0],
        mid[1],
        mid_lbls,
        parsed.output,
        ctx,
        not a.on_host(),
    )
    var fin_data = fin[0].copy()
    var fin_shape = fin[1].copy()
    if len(fin_shape) == 0:
        fin_shape.append(1)
    return Dynamic[A.dtype, out_rank](
        row_major(_dyn_shape_from[out_rank](fin_shape)), fin_data^, ctx
    )


# --- Public runtime-string overloads ---


def einsum[
    out_rank: Int, A: TensorLike
](subscripts: String, a: A) raises -> Dynamic[A.dtype, out_rank]:
    """Unary Einstein summation (`"ii->"`, `"ii->i"`, `"ij->ji"`, `"ij->i"`)."""
    return _unary_einsum_impl[out_rank](subscripts, a)


def einsum[
    out_rank: Int, A: TensorLike, B: TensorLike
](subscripts: String, a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype
):
    """Binary Einstein summation lowered to MAX `matmul` / `batched_matmul`."""
    return _binary_einsum_impl[out_rank](subscripts, a, b)


def einsum[
    out_rank: Int, A: TensorLike, B: TensorLike, C: TensorLike
](subscripts: String, a: A, b: B, c: C) raises -> Dynamic[
    A.dtype, out_rank
] where (B.dtype == A.dtype and C.dtype == A.dtype):
    """Ternary Einstein summation planned via `einsum_path` and lowered to MAX GEMM.
    """
    return _ternary_einsum_impl[out_rank](subscripts, a, b, c)


# --- Public compile-time subscript overloads (`einsum["ij,jk->ik", 2](a, b)`) ---


def einsum[
    subscripts: StaticString, out_rank: Int, A: TensorLike
](a: A) raises -> Dynamic[A.dtype, out_rank]:
    """Compile-time subscript unary Einstein summation."""
    return _unary_einsum_impl[out_rank](String(subscripts), a)


def einsum[
    subscripts: StaticString, out_rank: Int, A: TensorLike, B: TensorLike
](a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where B.dtype == A.dtype:
    """Compile-time subscript binary Einstein summation."""
    return _binary_einsum_impl[out_rank](String(subscripts), a, b)


def einsum[
    subscripts: StaticString,
    out_rank: Int,
    A: TensorLike,
    B: TensorLike,
    C: TensorLike,
](a: A, b: B, c: C) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype and C.dtype == A.dtype
):
    """Compile-time subscript ternary Einstein summation."""
    return _ternary_einsum_impl[out_rank](String(subscripts), a, b, c)
