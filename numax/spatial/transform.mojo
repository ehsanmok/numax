"""3D spatial rotations and spherical linear interpolation: `Rotation` and
`Slerp`, matching SciPy's `scipy.spatial.transform`.

**Tier 2.** Uses SciPy's scalar-last unit quaternion convention `[x, y, z, w]`
with `w >= 0` canonicalization, full interconversion (`from_quat`/`as_quat`,
`from_matrix`/`as_matrix`, `from_rotvec`/`as_rotvec`, `from_euler`/`as_euler`),
composition (`r1 * r2`), inversion (`.inv()`), `.magnitude()`, CPU/GPU batch
vector application (`.apply(vectors)`), and shortest-arc `Slerp`.

## The MAX gate

Nothing: MAX has no 3D rotation or quaternion transform library. **Extend.**
"""

from layout import Coord, coord_to_index_list, row_major
from max.gpu.host import DeviceContext
from numax.core._drive import _can_auto_gpu, elementwise
from std.collections import Array
from std.math import (
    acos as _acos,
    asin as _asin,
    atan2 as _atan2,
    cos as _cos,
    sin as _sin,
    sqrt as _sqrt,
)

from ..core.tensor import Dynamic, Static, _dyn_shape
from ..core.tensorlike import TensorLike

comptime _PI = 3.14159265358979323846
comptime _DEG2RAD = _PI / 180.0
comptime _RAD2DEG = 180.0 / _PI


def _abs(x: Float64) -> Float64:
    return -x if x < 0.0 else x


def _axis_quat(axis: Int, angle: Float64) -> Array[Float64, 4]:
    var h = 0.5 * angle
    var s = _sin(h)
    var c = _cos(h)
    var q = Array[Float64, 4](fill=0.0)
    q[axis] = s
    q[3] = c
    return q^


def _qmul(a: Array[Float64, 4], b: Array[Float64, 4]) -> Array[Float64, 4]:
    var ax = a[0]
    var ay = a[1]
    var az = a[2]
    var aw = a[3]
    var bx = b[0]
    var by = b[1]
    var bz = b[2]
    var bw = b[3]
    var out = Array[Float64, 4](fill=0.0)
    out[0] = aw * bx + ax * bw + ay * bz - az * by
    out[1] = aw * by - ax * bz + ay * bw + az * bx
    out[2] = aw * bz + ax * by - ay * bx + az * bw
    out[3] = aw * bw - ax * bx - ay * by - az * bz
    return out^


struct Rotation(Copyable, Movable):
    """A 3D rotation represented as a unit quaternion `[x, y, z, w]`
    (scalar-last, SciPy convention). `scipy.spatial.transform.Rotation`."""

    var x: Float64
    var y: Float64
    var z: Float64
    var w: Float64

    def __init__(out self, x: Float64, y: Float64, z: Float64, w: Float64):
        var nrm = _sqrt(x * x + y * y + z * z + w * w)
        if nrm == 0.0:
            self.x = 0.0
            self.y = 0.0
            self.z = 0.0
            self.w = 1.0
        else:
            var inv = 1.0 / nrm
            self.x = x * inv
            self.y = y * inv
            self.z = z * inv
            self.w = w * inv

    def __init__(out self, *, copy: Self):
        self.x = copy.x
        self.y = copy.y
        self.z = copy.z
        self.w = copy.w

    @staticmethod
    def identity() -> Rotation:
        """Return the identity rotation."""
        return Rotation(0.0, 0.0, 0.0, 1.0)

    @staticmethod
    def from_quat(q: Array[Float64, 4]) raises -> Rotation:
        """Construct from a scalar-last quaternion `[x, y, z, w]`."""
        var nrm = _sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        if nrm == 0.0:
            raise Error("Rotation.from_quat: zero-norm quaternion")
        return Rotation(q[0], q[1], q[2], q[3])

    @staticmethod
    def from_quat[
        T: TensorLike
    ](q: T) raises -> Rotation where (
        T.dtype.is_floating_point() and T.LayoutType.rank == 1
    ):
        """Construct from a 4-element `TensorLike` `[x, y, z, w]`."""
        if q.size() != 4:
            raise Error("Rotation.from_quat: expected 4 elements")
        var h = q.to_host()
        return Rotation(
            Float64(h[0]), Float64(h[1]), Float64(h[2]), Float64(h[3])
        )

    def as_quat(self) -> Array[Float64, 4]:
        """Return unit quaternion `[x, y, z, w]` (scalar-last)."""
        var out = Array[Float64, 4](fill=0.0)
        out[0] = self.x
        out[1] = self.y
        out[2] = self.z
        out[3] = self.w
        return out^

    @staticmethod
    def from_rotvec(rv: Array[Float64, 3], degrees: Bool = False) -> Rotation:
        """Construct from a 3D rotation vector (axis * angle)."""
        var scale = _DEG2RAD if degrees else 1.0
        var rx = rv[0] * scale
        var ry = rv[1] * scale
        var rz = rv[2] * scale
        var angle = _sqrt(rx * rx + ry * ry + rz * rz)
        var half_a = 0.5 * angle
        var s: Float64
        if angle < 1e-8:
            # sin(angle/2) / angle = 0.5 - angle^2/48 + ...
            s = 0.5 - (angle * angle) / 48.0
        else:
            s = _sin(half_a) / angle
        return Rotation(rx * s, ry * s, rz * s, _cos(half_a))

    def as_rotvec(self, degrees: Bool = False) -> Array[Float64, 3]:
        """Return the 3D rotation vector (axis * angle in `[-pi, pi]`)."""
        var qx = self.x
        var qy = self.y
        var qz = self.z
        var qw = self.w
        if qw < 0.0:
            qx = -qx
            qy = -qy
            qz = -qz
            qw = -qw
        var vnorm = _sqrt(qx * qx + qy * qy + qz * qz)
        var angle = 2.0 * _atan2(vnorm, qw)
        var mult: Float64
        if vnorm < 1e-8:
            mult = 2.0 / max(qw, 1e-12)
        else:
            mult = angle / vnorm
        if degrees:
            mult *= _RAD2DEG
        var out = Array[Float64, 3](fill=0.0)
        out[0] = qx * mult
        out[1] = qy * mult
        out[2] = qz * mult
        return out^

    @staticmethod
    def from_matrix[
        T: TensorLike
    ](m: T) raises -> Rotation where (
        T.dtype.is_floating_point() and T.LayoutType.rank == 2
    ):
        """Construct from a `3 x 3` rotation matrix using Shepperd's method."""
        if m.dim_at(0) != 3 or m.dim_at(1) != 3:
            raise Error("Rotation.from_matrix: expected 3x3 matrix")
        var h = m.to_host()
        var m00 = Float64(h[0])
        var m01 = Float64(h[1])
        var m02 = Float64(h[2])
        var m10 = Float64(h[3])
        var m11 = Float64(h[4])
        var m12 = Float64(h[5])
        var m20 = Float64(h[6])
        var m21 = Float64(h[7])
        var m22 = Float64(h[8])
        var tr = m00 + m11 + m22
        if tr > 0.0:
            var s = 2.0 * _sqrt(tr + 1.0)
            return Rotation(
                (m21 - m12) / s,
                (m02 - m20) / s,
                (m10 - m01) / s,
                0.25 * s,
            )
        elif m00 >= m11 and m00 >= m22:
            var s = 2.0 * _sqrt(1.0 + m00 - m11 - m22)
            return Rotation(
                0.25 * s,
                (m01 + m10) / s,
                (m02 + m20) / s,
                (m21 - m12) / s,
            )
        elif m11 >= m22:
            var s = 2.0 * _sqrt(1.0 + m11 - m00 - m22)
            return Rotation(
                (m01 + m10) / s,
                0.25 * s,
                (m12 + m21) / s,
                (m02 - m20) / s,
            )
        else:
            var s = 2.0 * _sqrt(1.0 + m22 - m00 - m11)
            return Rotation(
                (m02 + m20) / s,
                (m12 + m21) / s,
                0.25 * s,
                (m10 - m01) / s,
            )

    def as_matrix(self) raises -> Static[DType.float64, 3, 3]:
        """Return the `3 x 3` orthogonal rotation matrix."""
        var x = self.x
        var y = self.y
        var z = self.z
        var w = self.w
        var xx = x * x
        var yy = y * y
        var zz = z * z
        var xy = x * y
        var xz = x * z
        var yz = y * z
        var wx = w * x
        var wy = w * y
        var wz = w * z
        return Static[DType.float64, 3, 3](
            [
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
            ],
            DeviceContext.cpu(),
        )

    @staticmethod
    def from_euler(
        seq: String, angles: Array[Float64, 3], degrees: Bool = False
    ) raises -> Rotation:
        """Construct from 3 Euler angles (`seq` like `"xyz"`, `"zyx"`, `"XYZ"`, `"ZYX"`).

        Lowercase specifies extrinsic rotations around fixed axes; uppercase
        specifies intrinsic rotations around body-fixed axes.
        """
        if seq.byte_length() != 3:
            raise Error("Rotation.from_euler: sequence must have length 3")
        var bytes = seq.as_bytes()
        var intrinsic = bytes[0] >= 65 and bytes[0] <= 90
        var axes = Array[Int, 3](fill=0)
        for i in range(3):
            var c = Int(bytes[i])
            if intrinsic:
                if c < 65 or c > 90:
                    raise Error("Rotation.from_euler: mixed case in sequence")
                c += 32
            if c == 120:  # 'x'
                axes[i] = 0
            elif c == 121:  # 'y'
                axes[i] = 1
            elif c == 122:  # 'z'
                axes[i] = 2
            else:
                raise Error("Rotation.from_euler: axis must be x, y, or z")
        var scale = _DEG2RAD if degrees else 1.0
        var q0 = _axis_quat(axes[0], angles[0] * scale)
        var q1 = _axis_quat(axes[1], angles[1] * scale)
        var q2 = _axis_quat(axes[2], angles[2] * scale)
        var q: Array[Float64, 4]
        if intrinsic:
            # Intrinsic A-B-C == R_A * R_B * R_C
            q = _qmul(_qmul(q0, q1), q2)
        else:
            # Extrinsic a-b-c == R_c * R_b * R_a
            q = _qmul(_qmul(q2, q1), q0)
        return Rotation(q[0], q[1], q[2], q[3])

    def as_euler(
        self, seq: String, degrees: Bool = False
    ) raises -> Array[Float64, 3]:
        """Extract 3 Euler angles for standard Tait-Bryan / proper Euler
        sequences (`"xyz"`, `"zyx"`, `"XYZ"`, `"ZYX"`, `"zyz"`, `"ZYZ"`)."""
        var m = self.as_matrix()
        var r00 = m[0, 0]
        var r01 = m[0, 1]
        var r02 = m[0, 2]
        var r10 = m[1, 0]
        var r11 = m[1, 1]
        var r12 = m[1, 2]
        var r20 = m[2, 0]
        var r21 = m[2, 1]
        var r22 = m[2, 2]
        var a0: Float64
        var a1: Float64
        var a2: Float64
        if seq == "xyz" or seq == "ZYX":
            # R = Rz(c) * Ry(b) * Rx(a)
            var sb = max(-1.0, min(1.0, -r20))
            var b = _asin(sb)
            var a: Float64
            var c: Float64
            if _abs(_cos(b)) > 1e-8:
                a = _atan2(r21, r22)
                c = _atan2(r10, r00)
            else:
                a = _atan2(-r12, r11)
                c = 0.0
            if seq == "xyz":
                a0 = a
                a1 = b
                a2 = c
            else:
                a0 = c
                a1 = b
                a2 = a
        elif seq == "zyx" or seq == "XYZ":
            # R = Rx(a) * Ry(b) * Rz(c)
            var sb = max(-1.0, min(1.0, r02))
            var b = _asin(sb)
            var a: Float64
            var c: Float64
            if _abs(_cos(b)) > 1e-8:
                a = _atan2(-r12, r22)
                c = _atan2(-r01, r00)
            else:
                a = _atan2(r21, r11)
                c = 0.0
            if seq == "XYZ":
                a0 = a
                a1 = b
                a2 = c
            else:
                a0 = c
                a1 = b
                a2 = a
        elif seq == "zyz" or seq == "ZYZ":
            var cb = max(-1.0, min(1.0, r22))
            var b = _acos(cb)
            var a: Float64
            var c: Float64
            if _abs(_sin(b)) > 1e-8:
                a = _atan2(r12, r02)
                c = _atan2(r21, -r20)
            else:
                a = _atan2(r10, r00)
                c = 0.0
            if seq == "ZYZ":
                a0 = a
                a1 = b
                a2 = c
            else:
                a0 = c
                a1 = b
                a2 = a
        else:
            raise Error(
                "Rotation.as_euler: unsupported sequence '",
                seq,
                "' (supported: xyz, zyx, XYZ, ZYX, zyz, ZYZ)",
            )
        var s = _RAD2DEG if degrees else 1.0
        var out = Array[Float64, 3](fill=0.0)
        out[0] = a0 * s
        out[1] = a1 * s
        out[2] = a2 * s
        return out^

    def inv(self) -> Rotation:
        """Inverse (conjugate) rotation."""
        return Rotation(-self.x, -self.y, -self.z, self.w)

    def magnitude(self) -> Float64:
        """Rotation angle in `[0, pi]` radians."""
        var vnorm = _sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        return 2.0 * _atan2(vnorm, _abs(self.w))

    def __mul__(self, other: Rotation) -> Rotation:
        """Compose rotations `self * other` (apply `other` first, then `self`).
        """
        var q = _qmul(self.as_quat(), other.as_quat())
        return Rotation(q[0], q[1], q[2], q[3])

    def apply(
        self, v: Array[Float64, 3], inverse: Bool = False
    ) -> Array[Float64, 3]:
        """Rotate a single 3D vector."""
        var r = self.inv() if inverse else Rotation(
            self.x, self.y, self.z, self.w
        )
        var qx = r.x
        var qy = r.y
        var qz = r.z
        var qw = r.w
        # v' = v + 2 * cross(q_vec, cross(q_vec, v) + qw * v)
        var tx = 2.0 * (qy * v[2] - qz * v[1])
        var ty = 2.0 * (qz * v[0] - qx * v[2])
        var tz = 2.0 * (qx * v[1] - qy * v[0])
        var out = Array[Float64, 3](fill=0.0)
        out[0] = v[0] + qw * tx + (qy * tz - qz * ty)
        out[1] = v[1] + qw * ty + (qz * tx - qx * tz)
        out[2] = v[2] + qw * tz + (qx * ty - qy * tx)
        return out^

    def apply[
        T: TensorLike, gpu: Optional[Bool] = None
    ](self, vectors: T, inverse: Bool = False) raises -> Dynamic[
        T.dtype, 2
    ] where (T.dtype.is_floating_point() and T.LayoutType.rank == 2):
        """Rotate an `n x 3` batch of vectors on `vectors`'s own device (CPU or GPU).
        """
        var n = vectors.dim_at(0)
        if vectors.dim_at(1) != 3:
            raise Error("Rotation.apply: expected an n x 3 tensor")
        comptime dtype = T.dtype
        var r = self.inv() if inverse else Rotation(
            self.x, self.y, self.z, self.w
        )
        var qx = Scalar[dtype](r.x)
        var qy = Scalar[dtype](r.y)
        var qz = Scalar[dtype](r.z)
        var qw = Scalar[dtype](r.w)
        var ctx = vectors.context()
        var out = Dynamic[dtype, 2](row_major(_dyn_shape[2](n, 3)), ctx)
        var sv = vectors.tile()
        var dv = out.tile()

        @always_inline
        def run_apply[
            use_gpu: Bool
        ]() raises {
            var sv, var dv, var qx, var qy, var qz, var qw, var n, var ctx
        }:
            @always_inline
            def body[
                w: Int, alignment: Int = 1
            ](coord: Coord) {var sv, var dv, var qx, var qy, var qz, var qw}:
                var i = coord_to_index_list(coord)[0]
                var vx = sv[Coord(i, 0)]
                var vy = sv[Coord(i, 1)]
                var vz = sv[Coord(i, 2)]
                var two = Scalar[dtype](2)
                var tx = two * (qy * vz - qz * vy)
                var ty = two * (qz * vx - qx * vz)
                var tz = two * (qx * vy - qy * vx)
                dv.store[1](Coord(i, 0), vx + qw * tx + (qy * tz - qz * ty))
                dv.store[1](Coord(i, 1), vy + qw * ty + (qz * tx - qx * tz))
                dv.store[1](Coord(i, 2), vz + qw * tz + (qx * ty - qy * tx))

            elementwise[simd_width=1, target="gpu" if use_gpu else "cpu"](
                body, Coord(n), ctx
            )
            ctx.synchronize()

        comptime if gpu:
            run_apply[gpu.value()]()
        else:
            comptime if _can_auto_gpu[dtype]():
                if not vectors.on_host():
                    run_apply[True]()
                    return out^
            run_apply[False]()
        return out^


struct Slerp(Movable):
    """Spherical Linear Interpolation of rotations.
    `scipy.spatial.transform.Slerp`."""

    var times: List[Float64]
    var rotations: List[Rotation]

    def __init__(
        out self, var times: List[Float64], var rotations: List[Rotation]
    ) raises:
        if len(times) < 2 or len(times) != len(rotations):
            raise Error(
                "Slerp: need at least 2 strictly increasing times matching"
                " rotations"
            )
        for i in range(1, len(times)):
            if times[i] <= times[i - 1]:
                raise Error("Slerp: times must be strictly increasing")
        self.times = times^
        self.rotations = rotations^

    def __call__(self, t: Float64) raises -> Rotation:
        """Interpolate rotation at time `t` within `[times[0], times[-1]]`."""
        var m = len(self.times)
        if t < self.times[0] - 1e-12 or t > self.times[m - 1] + 1e-12:
            raise Error("Slerp: query time outside keyframe range")
        var idx = 0
        while idx < m - 2 and self.times[idx + 1] < t:
            idx += 1
        var t0 = self.times[idx]
        var t1 = self.times[idx + 1]
        var alpha = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
        var r0 = self.rotations[idx].copy()
        var r1 = self.rotations[idx + 1].copy()
        var x0 = r0.x
        var y0 = r0.y
        var z0 = r0.z
        var w0 = r0.w
        var x1 = r1.x
        var y1 = r1.y
        var z1 = r1.z
        var w1 = r1.w
        var dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
        if dot < 0.0:
            x1 = -x1
            y1 = -y1
            z1 = -z1
            w1 = -w1
            dot = -dot
        dot = min(1.0, dot)
        if dot > 0.999999:
            return Rotation(
                (1.0 - alpha) * x0 + alpha * x1,
                (1.0 - alpha) * y0 + alpha * y1,
                (1.0 - alpha) * z0 + alpha * z1,
                (1.0 - alpha) * w0 + alpha * w1,
            )
        var theta = _acos(dot)
        var sin_t = _sin(theta)
        var s0 = _sin((1.0 - alpha) * theta) / sin_t
        var s1 = _sin(alpha * theta) / sin_t
        return Rotation(
            s0 * x0 + s1 * x1,
            s0 * y0 + s1 * y1,
            s0 * z0 + s1 * z1,
            s0 * w0 + s1 * w1,
        )

    def __call__(self, ts: List[Float64]) raises -> List[Rotation]:
        """Interpolate rotations at a list of query times."""
        var out = List[Rotation](capacity=len(ts))
        for i in range(len(ts)):
            out.append(self(ts[i]))
        return out^
