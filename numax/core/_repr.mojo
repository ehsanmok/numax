"""Compile-time reflection formatting for numax result structs.

Uses Mojo 1.3's `std.reflection.reflect[T]` to derive `Writable` output
(`StructName(field1=val1, field2=val2, ...)`) with zero per-struct formatting
boilerplate and zero runtime reflection overhead.
"""

from std.builtin.rebind import downcast
from std.reflection import reflect


def _write_reflected_field[FT: AnyType](field: FT, mut writer: Some[Writer]):
    """Write a single reflected struct field using its `Writable` impl if
    available, or `<BaseName>` as a compact fallback."""
    comptime if conforms_to(FT, Writable):
        rebind[downcast[FT, Writable]](field).write_to(writer)
    else:
        writer.write("<", reflect[FT].base_name(), ">")


def write_struct[T: AnyType](value: T, mut writer: Some[Writer]):
    """Format any struct `value` as `StructName(field=val, ...)` at compile time.

    Skips private fields whose names start with `_`. Works on `Movable`-only
    (non-`Copyable`) structs such as tensor-owning solver results because every
    field is borrowed via `reflect[T].field_ref`.

    Parameters:
        T: The reflected struct type.

    Args:
        value: The struct instance to format.
        writer: Destination `Writer`.
    """
    comptime name = reflect[T].base_name()
    comptime n = reflect[T].field_count()
    comptime names = reflect[T].field_names()
    comptime types = reflect[T].field_types()

    writer.write(name, "(")
    var written = False
    comptime for i in range(n):
        comptime fname = names[i]
        comptime if not fname.startswith("_"):
            if written:
                writer.write(", ")
            written = True
            comptime FT = types[i]
            writer.write(fname, "=")
            ref field = reflect[T].field_ref[i](value)
            _write_reflected_field[FT](rebind[FT](field), writer)
    writer.write(")")
