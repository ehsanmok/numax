"""Delimited text array I/O: `savetxt`, `loadtxt`, and `loadtxt_1d`.

Supports whitespace-delimited and custom-delimiter (CSV/TSV) text tables,
comment lines and inline comments, `skiprows`, and optional headers, matching
`numpy.savetxt` and `numpy.loadtxt`.

Tier 2, `Plain`-only, host-side.
"""

from layout.layout import row_major
from max.gpu.host import DeviceContext

from ..core.tensor import Dynamic, _context, _dyn_shape
from ..core.tensorlike import TensorLike


def _is_space(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" ")) or b == UInt8(ord("\t")) or b == UInt8(ord("\r"))
    )


def _strip_comment(line: String, comments: String) -> String:
    if comments.byte_length() == 0:
        return line
    var pos = line.find(comments)
    if pos:
        return String(line[byte = 0 : pos.value()])
    return line


def _split_fields(line: String, delimiter: String) -> List[String]:
    var out = List[String]()
    var bytes = line.as_bytes()
    var n = len(bytes)
    if delimiter.byte_length() == 0:
        var i = 0
        while i < n:
            while i < n and _is_space(bytes[i]):
                i += 1
            var start = i
            while i < n and not _is_space(bytes[i]):
                i += 1
            if i > start:
                out.append(
                    String(StringSpan(unsafe_from_utf8=Span(bytes)[start:i]))
                )
        return out^

    var dlen = delimiter.byte_length()
    var start = 0
    while start <= n:
        var found = line.find(delimiter, start)
        var end = found.value() if found else n
        var s = start
        var e = end
        while s < e and _is_space(bytes[s]):
            s += 1
        while e > s and _is_space(bytes[e - 1]):
            e -= 1
        out.append(String(StringSpan(unsafe_from_utf8=Span(bytes)[s:e])))
        if not found:
            break
        start = end + dlen
    return out^


def _parse_scalar[dtype: DType](token: String) raises -> Scalar[dtype]:
    comptime if dtype.is_floating_point():
        return Scalar[dtype](Float64(token))
    elif dtype.is_integral():
        return Scalar[dtype](Int(token))
    else:
        return Scalar[dtype](Float64(token) != 0.0)


def savetxt[
    T: TensorLike
](
    path: String,
    a: T,
    delimiter: String = " ",
    header: String = "",
    comments: String = "# ",
) raises where (T.LayoutType.rank == 1 or T.LayoutType.rank == 2):
    """Write a 1-D or 2-D `Tensor` to a delimited text file (`numpy.savetxt`).

    Parameters:
        T: A rank-1 or rank-2 `TensorLike`.

    Args:
        path: Output file path.
        a: Tensor to write (pulled to host via `to_host()`).
        delimiter: String separating columns on each line (default `" "`).
        header: Optional header string written before the data, prefixed by
            `comments`.
        comments: Prefix prepended to `header` lines (default `"# "`).
    """
    var vals = a.to_host()
    var out = String("")
    if header.byte_length() > 0:
        out += comments + header + "\n"

    comptime if T.LayoutType.rank == 1:
        for i in range(len(vals)):
            out += String(vals[i]) + "\n"
    else:
        var rows = a.dim_at(0)
        var cols = a.dim_at(1)
        for r in range(rows):
            for c in range(cols):
                if c > 0:
                    out += delimiter
                out += String(vals[r * cols + c])
            out += "\n"

    var f = open(path, "w")
    f.write(out)
    f^.close()


def loadtxt[
    dtype: DType = DType.float64
](
    path: String,
    delimiter: String = "",
    comments: String = "#",
    skiprows: Int = 0,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 2]:
    """Load a 2-D table of numbers from a text file (`numpy.loadtxt`).

    Empty lines and lines starting with `comments` are skipped after the first
    `skiprows` physical lines. When `delimiter` is empty (`""`), columns are
    split on arbitrary whitespace.

    Parameters:
        dtype: Target element dtype (default `DType.float64`).

    Args:
        path: Input text file path.
        delimiter: Column separator (`""` splits on whitespace, `","` for CSV).
        comments: Comment prefix (default `"#"`).
        skiprows: Number of leading lines to skip (default `0`).
        ctx: Target device context (host when absent).

    Returns:
        A rank-2 `Dynamic[dtype, 2]` tensor of shape `(rows, cols)`.
    """
    var f = open(path, "r")
    var content = f.read()
    f^.close()

    var lines = content.split("\n")
    var flat = List[Scalar[dtype]]()
    var rows = 0
    var cols = -1

    for idx in range(len(lines)):
        if idx < skiprows:
            continue
        var clean = _strip_comment(String(lines[idx]), comments)
        var fields = _split_fields(clean, delimiter)
        if len(fields) == 0:
            continue
        if len(fields) == 1 and fields[0].byte_length() == 0:
            continue
        if cols < 0:
            cols = len(fields)
        elif len(fields) != cols:
            raise Error(
                "numax.io.loadtxt: inconsistent column count on line ",
                idx + 1,
                " (got ",
                len(fields),
                ", expected ",
                cols,
                ")",
            )
        for c in range(cols):
            flat.append(_parse_scalar[dtype](fields[c]))
        rows += 1

    if rows == 0 or cols <= 0:
        raise Error("numax.io.loadtxt: no numeric data found in '", path, "'")

    var result = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](rows, cols)), _context(ctx)
    )
    result.copy_from_host(flat)
    return result^


def loadtxt_1d[
    dtype: DType = DType.float64
](
    path: String,
    delimiter: String = "",
    comments: String = "#",
    skiprows: Int = 0,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 1]:
    """Load a 1-D vector of numbers from a text file (flattening across lines).
    """
    var f = open(path, "r")
    var content = f.read()
    f^.close()

    var lines = content.split("\n")
    var flat = List[Scalar[dtype]]()
    for idx in range(len(lines)):
        if idx < skiprows:
            continue
        var clean = _strip_comment(String(lines[idx]), comments)
        var fields = _split_fields(clean, delimiter)
        for c in range(len(fields)):
            if fields[c].byte_length() > 0:
                flat.append(_parse_scalar[dtype](fields[c]))

    var result = Dynamic[dtype, 1](
        row_major(_dyn_shape[1](len(flat))), _context(ctx)
    )
    result.copy_from_host(flat)
    return result^
