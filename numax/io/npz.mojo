"""NumPy `.npz` archive interchange: `savez`, `loadz`, `NpzArchive`, and
`NpzFile`.

A `.npz` archive is a standard ZIP container storing one `<name>.npy` entry
per named array (uncompressed ZIP store, method 0, with IEEE 802.3 CRC-32),
byte-compatible with `numpy.savez` and `numpy.load` with zero Python or zlib
dependencies.

Tier 2, `Plain`-only, host-side.
"""

from layout.layout import row_major
from max.gpu.host import DeviceContext

from ..core.tensor import Dynamic, Static, _context, _dyn_shape_from
from ..core.tensorlike import TensorLike
from .npy import _decode_npy_bytes, _encode_npy_bytes


def _crc32(data: List[UInt8]) -> UInt32:
    """IEEE 802.3 CRC-32 (polynomial `0xEDB88320`), used by ZIP headers."""
    var crc = UInt32(0xFFFFFFFF)
    for i in range(len(data)):
        crc ^= UInt32(data[i])
        for _ in range(8):
            if (crc & 1) != 0:
                crc = (crc >> 1) ^ UInt32(0xEDB88320)
            else:
                crc >>= 1
    return crc ^ UInt32(0xFFFFFFFF)


def _push_u16(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _push_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def _read_u16(data: List[UInt8], off: Int) -> Int:
    return Int(data[off]) | (Int(data[off + 1]) << 8)


def _read_u32(data: List[UInt8], off: Int) -> Int:
    return (
        Int(data[off])
        | (Int(data[off + 1]) << 8)
        | (Int(data[off + 2]) << 16)
        | (Int(data[off + 3]) << 24)
    )


struct NpzArchive(Movable):
    """Builder for writing multiple named `Tensor`s into a single `.npz`
    archive compatible with `numpy.load`."""

    var _names: List[String]
    var _payloads: List[List[UInt8]]

    def __init__(out self):
        self._names = List[String]()
        self._payloads = List[List[UInt8]]()

    def add[T: TensorLike](mut self, name: String, a: T) raises:
        """Add `a` under key `name` (stored as `<name>.npy`)."""
        var entry = name if name.endswith(".npy") else String(name, ".npy")
        self._names.append(entry^)
        self._payloads.append(_encode_npy_bytes(a))

    def save(self, path: String) raises:
        """Write all added entries to `path` as an uncompressed `.npz` ZIP."""
        var out = List[UInt8]()
        var offsets = List[Int](capacity=len(self._names))
        var crcs = List[UInt32](capacity=len(self._names))

        # Local file headers + raw .npy payloads
        for i in range(len(self._names)):
            var name_bytes = self._names[i].as_bytes()
            var nlen = len(name_bytes)
            var plen = len(self._payloads[i])
            var crc = _crc32(self._payloads[i])
            offsets.append(len(out))
            crcs.append(crc)

            # Local file header signature: PK\x03\x04
            _push_u32(out, UInt32(0x04034B50))
            _push_u16(out, 20)  # version needed to extract (2.0)
            _push_u16(out, 0)  # flags
            _push_u16(out, 0)  # compression method: store
            _push_u16(out, 0)  # mod time
            _push_u16(out, 0)  # mod date
            _push_u32(out, crc)
            _push_u32(out, UInt32(plen))
            _push_u32(out, UInt32(plen))
            _push_u16(out, nlen)
            _push_u16(out, 0)  # extra field length
            for j in range(nlen):
                out.append(name_bytes[j])
            for j in range(plen):
                out.append(self._payloads[i][j])

        # Central directory
        var cd_offset = len(out)
        for i in range(len(self._names)):
            var name_bytes = self._names[i].as_bytes()
            var nlen = len(name_bytes)
            var plen = len(self._payloads[i])
            _push_u32(out, UInt32(0x02014B50))  # central dir signature
            _push_u16(out, 20)  # version made by
            _push_u16(out, 20)  # version needed
            _push_u16(out, 0)  # flags
            _push_u16(out, 0)  # method: store
            _push_u16(out, 0)  # mod time
            _push_u16(out, 0)  # mod date
            _push_u32(out, crcs[i])
            _push_u32(out, UInt32(plen))
            _push_u32(out, UInt32(plen))
            _push_u16(out, nlen)
            _push_u16(out, 0)  # extra length
            _push_u16(out, 0)  # comment length
            _push_u16(out, 0)  # disk number
            _push_u16(out, 0)  # internal attrs
            _push_u32(out, UInt32(0))  # external attrs
            _push_u32(out, UInt32(offsets[i]))
            for j in range(nlen):
                out.append(name_bytes[j])
        var cd_size = len(out) - cd_offset

        # End of central directory record: PK\x05\x06
        _push_u32(out, UInt32(0x06054B50))
        _push_u16(out, 0)  # disk number
        _push_u16(out, 0)  # central dir disk
        _push_u16(out, len(self._names))
        _push_u16(out, len(self._names))
        _push_u32(out, UInt32(cd_size))
        _push_u32(out, UInt32(cd_offset))
        _push_u16(out, 0)  # comment length

        var f = open(path, "w")
        f.write_bytes(Span(out))
        f^.close()


struct NpzFile(Movable):
    """Reader for `.npz` archives produced by `numax.io.savez` or
    `numpy.savez`."""

    var _names: List[String]
    var _payloads: List[List[UInt8]]

    def __init__(
        out self,
        var names: List[String],
        var payloads: List[List[UInt8]],
    ):
        self._names = names^
        self._payloads = payloads^

    def files(self) -> List[String]:
        """Names of all arrays stored in the archive (with `.npy` stripped)."""
        var out = List[String](capacity=len(self._names))
        for i in range(len(self._names)):
            out.append(self._names[i])
        return out^

    def contains(self, name: String) -> Bool:
        """Whether the archive contains an array named `name`."""
        for i in range(len(self._names)):
            if self._names[i] == name:
                return True
        return False

    def _find(self, name: String) raises -> Int:
        var key = name
        if key.endswith(".npy"):
            var stripped = String(key[byte = 0 : key.byte_length() - 4])
            key = stripped^
        for i in range(len(self._names)):
            if self._names[i] == key:
                return i
        raise Error(
            "numax.io.loadz: key '", name, "' not found in .npz archive"
        )

    def get[
        dtype: DType, *dims: Int
    ](
        self,
        name: String,
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Static[dtype, *dims]:
        """Load array `name` into a statically shaped `Static[dtype, *dims]`."""
        var idx = self._find(name)
        var file_dims = List[Int]()
        var values = _decode_npy_bytes[dtype=dtype](
            self._payloads[idx], file_dims
        )
        comptime rank = dims.__len__()
        if len(file_dims) != rank:
            raise Error(
                "numax.io.loadz: rank mismatch for '",
                name,
                "' (file rank ",
                len(file_dims),
                ", expected ",
                rank,
                ")",
            )
        comptime for d in range(rank):
            if file_dims[d] != dims[d]:
                raise Error(
                    "numax.io.loadz: shape mismatch for '",
                    name,
                    "' along axis ",
                    d,
                )
        return Static[dtype, *dims](values^, _context(ctx))

    def get_dyn[
        dtype: DType, rank: Int
    ](
        self,
        name: String,
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Dynamic[dtype, rank]:
        """Load array `name` into a `Dynamic[dtype, rank]` at its stored shape.
        """
        var idx = self._find(name)
        var file_dims = List[Int]()
        var values = _decode_npy_bytes[dtype=dtype](
            self._payloads[idx], file_dims
        )
        if len(file_dims) != rank:
            raise Error(
                "numax.io.loadz: rank mismatch for '",
                name,
                "' (file rank ",
                len(file_dims),
                ", expected ",
                rank,
                ")",
            )
        var result = Dynamic[dtype, rank](
            row_major(_dyn_shape_from[rank](file_dims)), _context(ctx)
        )
        result.copy_from_host(values)
        return result^


def loadz(path: String) raises -> NpzFile:
    """Open an uncompressed `.npz` archive (from `numax.io.savez` or
    `numpy.savez`) and index its `.npy` entries.

    Raises if the file is not a valid ZIP archive or contains deflate-compressed
    entries (`savez_compressed`).
    """
    var f = open(path, "r")
    var data = f.read_bytes()
    f^.close()

    var names = List[String]()
    var payloads = List[List[UInt8]]()
    var n = len(data)
    var pos = 0
    while pos + 30 <= n:
        var sig = _read_u32(data, pos)
        if sig == 0x02014B50 or sig == 0x06054B50:
            break
        if sig != 0x04034B50:
            raise Error("numax.io.loadz: invalid ZIP local header in .npz file")
        var flags = _read_u16(data, pos + 6)
        var method = _read_u16(data, pos + 8)
        if method != 0:
            raise Error(
                "numax.io.loadz: compressed .npz entry (method ",
                method,
                ") is not supported; re-save with numpy.savez (uncompressed)",
            )
        var comp_size = _read_u32(data, pos + 18)
        var name_len = _read_u16(data, pos + 26)
        var extra_len = _read_u16(data, pos + 28)
        var name_start = pos + 30
        var data_start = name_start + name_len + extra_len
        if data_start > n:
            raise Error("numax.io.loadz: truncated .npz entry header")
        # Handle data descriptor (flag bit 3) by scanning central directory if needed
        if (flags & 0x08) != 0 and comp_size == 0:
            raise Error(
                "numax.io.loadz: streamed ZIP data descriptors are not"
                " supported"
            )
        if data_start + comp_size > n:
            raise Error("numax.io.loadz: truncated .npz entry payload")
        var entry_name = String(
            StringSpan(
                unsafe_from_utf8=Span(data)[name_start : name_start + name_len]
            )
        )
        if entry_name.endswith(".npy"):
            var stripped_name = String(
                entry_name[byte = 0 : entry_name.byte_length() - 4]
            )
            entry_name = stripped_name^
        var buf = List[UInt8](capacity=comp_size)
        for i in range(comp_size):
            buf.append(data[data_start + i])
        names.append(entry_name^)
        payloads.append(buf^)
        pos = data_start + comp_size

    if len(names) == 0:
        raise Error("numax.io.loadz: no entries found in .npz archive")
    return NpzFile(names^, payloads^)


def savez[T: TensorLike](path: String, name: String, a: T) raises:
    """Save a single named tensor to an uncompressed `.npz` archive."""
    var ar = NpzArchive()
    ar.add(name, a)
    ar.save(path)


def savez[
    T1: TensorLike, T2: TensorLike
](path: String, name1: String, a1: T1, name2: String, a2: T2) raises:
    """Save two named tensors to an uncompressed `.npz` archive."""
    var ar = NpzArchive()
    ar.add(name1, a1)
    ar.add(name2, a2)
    ar.save(path)


def savez[
    T1: TensorLike, T2: TensorLike, T3: TensorLike
](
    path: String,
    name1: String,
    a1: T1,
    name2: String,
    a2: T2,
    name3: String,
    a3: T3,
) raises:
    """Save three named tensors to an uncompressed `.npz` archive."""
    var ar = NpzArchive()
    ar.add(name1, a1)
    ar.add(name2, a2)
    ar.add(name3, a3)
    ar.save(path)
