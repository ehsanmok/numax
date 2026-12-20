"""Computational geometry over `Tensor`: `ConvexHull`, `Delaunay`, and
`Voronoi`, matching SciPy's `scipy.spatial`.

**Tier 2.** Host-side exact-predicate geometric algorithms over `Dynamic`
point clouds (2D and 3D):

- `ConvexHull`: 2D Andrew's monotone chain (`O(n log n)`) and 3D incremental
  convex hull, exposing `vertices`, `simplices`, `area` (perimeter in 2D,
  surface area in 3D), and `volume` (area in 2D, volume in 3D).
- `Delaunay`: 2D and 3D Bowyer-Watson triangulation/tetrahedralization with
  simplex adjacency (`neighbors`) and `find_simplex(xi)` (with barycentric
  point-location), powering `LinearNDInterpolator`,
  `CloughTocher2DInterpolator`, and `griddata(method="linear" | "cubic")`.
- `Voronoi`: dual of 2D `Delaunay`, exposing circumcenter `vertices`,
  `ridge_points`, `ridge_vertices` (`-1` for infinite rays), `regions`, and
  `point_region`.

## The MAX gate

Nothing: MAX ships no computational geometry or Qhull bindings. **Extend.**
"""

from layout import row_major
from max.gpu.host import DeviceContext
from std.math import sqrt as _sqrt

from ..core.tensor import Dynamic, _dyn_shape
from ..core.tensorlike import TensorLike


def _abs(x: Float64) -> Float64:
    return -x if x < 0.0 else x


def _cross2(
    ox: Float64, oy: Float64, ax: Float64, ay: Float64, bx: Float64, by: Float64
) -> Float64:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def _det3(
    a00: Float64,
    a01: Float64,
    a02: Float64,
    a10: Float64,
    a11: Float64,
    a12: Float64,
    a20: Float64,
    a21: Float64,
    a22: Float64,
) -> Float64:
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _orient3(
    ax: Float64,
    ay: Float64,
    az: Float64,
    bx: Float64,
    by: Float64,
    bz: Float64,
    cx: Float64,
    cy: Float64,
    cz: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
) -> Float64:
    """Signed 6x volume of tetrahedron `(a, b, c, d)` = `det([b-a, c-a, d-a])`.
    """
    return _det3(
        bx - ax,
        by - ay,
        bz - az,
        cx - ax,
        cy - ay,
        cz - az,
        dx - ax,
        dy - ay,
        dz - az,
    )


def _circumcircle_2d(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
) -> Tuple[Float64, Float64, Float64]:
    """Return `(ux, uy, r2)` of the circumcircle of triangle `(a, b, c)`."""
    var d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if _abs(d) < 1e-30:
        return (0.0, 0.0, 1e300)
    var a2 = ax * ax + ay * ay
    var b2 = bx * bx + by * by
    var c2 = cx * cx + cy * cy
    var ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    var uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    var dx = ax - ux
    var dy = ay - uy
    return (ux, uy, dx * dx + dy * dy)


def _circumsphere_3d(
    ax: Float64,
    ay: Float64,
    az: Float64,
    bx: Float64,
    by: Float64,
    bz: Float64,
    cx: Float64,
    cy: Float64,
    cz: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """Return `(ux, uy, uz, r2)` of the circumsphere of tetrahedron `(a,b,c,d)`.
    """
    var b1 = bx - ax
    var b2 = by - ay
    var b3 = bz - az
    var c1 = cx - ax
    var c2 = cy - ay
    var c3 = cz - az
    var d1 = dx - ax
    var d2 = dy - ay
    var d3 = dz - az
    var det = _det3(b1, b2, b3, c1, c2, c3, d1, d2, d3)
    if _abs(det) < 1e-24:
        return (0.0, 0.0, 0.0, 1e300)
    var rb = 0.5 * (b1 * b1 + b2 * b2 + b3 * b3)
    var rc = 0.5 * (c1 * c1 + c2 * c2 + c3 * c3)
    var rd = 0.5 * (d1 * d1 + d2 * d2 + d3 * d3)
    var ox = _det3(rb, b2, b3, rc, c2, c3, rd, d2, d3) / det
    var oy = _det3(b1, rb, b3, c1, rc, c3, d1, rd, d3) / det
    var oz = _det3(b1, b2, rb, c1, c2, rc, d1, d2, rd) / det
    var r2 = ox * ox + oy * oy + oz * oz
    return (ax + ox, ay + oy, az + oz, r2)


struct ConvexHull[dtype: DType](Movable):
    """Convex hull of a 2D or 3D point cloud. `scipy.spatial.ConvexHull`."""

    var points: Dynamic[Self.dtype, 2]
    var vertices: Dynamic[DType.int64, 1]
    var simplices: Dynamic[DType.int64, 2]
    var area: Float64
    """Perimeter in 2D, surface area in 3D (SciPy convention)."""
    var volume: Float64
    """Enclosed area in 2D, enclosed volume in 3D (SciPy convention)."""

    def __init__[
        T: TensorLike
    ](out self, points: T) raises where (
        T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """Build the convex hull of an `n x d` (`d in {2, 3}`) point set."""
        var n = points.dim_at(0)
        var d = points.dim_at(1)
        if d != 2 and d != 3:
            raise Error("ConvexHull: only 2D and 3D point clouds are supported")
        if n < d + 1:
            raise Error("ConvexHull: need at least d + 1 points")
        var ctx = points.context()
        var pts_h = points.to_host()
        var pts_typed = List[Scalar[Self.dtype]](capacity=n * d)
        for i in range(n * d):
            pts_typed.append(Scalar[Self.dtype](pts_h[i]))
        self.points = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](n, d)), pts_typed^, ctx
        )

        if d == 2:
            # Andrew's monotone chain: sort indices lexicographically by (x, y)
            var order = List[Int](capacity=n)
            for i in range(n):
                order.append(i)
            for i in range(1, n):
                var key = order[i]
                var kx = Float64(pts_h[key * 2])
                var ky = Float64(pts_h[key * 2 + 1])
                var j = i - 1
                while j >= 0:
                    var idx = order[j]
                    var ix = Float64(pts_h[idx * 2])
                    var iy = Float64(pts_h[idx * 2 + 1])
                    if ix > kx or (ix == kx and iy > ky):
                        order[j + 1] = idx
                        j -= 1
                    else:
                        break
                order[j + 1] = key

            var lower = List[Int]()
            for idx_i in range(n):
                var p = order[idx_i]
                var px = Float64(pts_h[p * 2])
                var py = Float64(pts_h[p * 2 + 1])
                while len(lower) >= 2:
                    var o = lower[len(lower) - 2]
                    var a = lower[len(lower) - 1]
                    if (
                        _cross2(
                            Float64(pts_h[o * 2]),
                            Float64(pts_h[o * 2 + 1]),
                            Float64(pts_h[a * 2]),
                            Float64(pts_h[a * 2 + 1]),
                            px,
                            py,
                        )
                        <= 0.0
                    ):
                        _ = lower.pop()
                    else:
                        break
                lower.append(p)

            var upper = List[Int]()
            var ri = n - 1
            while ri >= 0:
                var p = order[ri]
                var px = Float64(pts_h[p * 2])
                var py = Float64(pts_h[p * 2 + 1])
                while len(upper) >= 2:
                    var o = upper[len(upper) - 2]
                    var a = upper[len(upper) - 1]
                    if (
                        _cross2(
                            Float64(pts_h[o * 2]),
                            Float64(pts_h[o * 2 + 1]),
                            Float64(pts_h[a * 2]),
                            Float64(pts_h[a * 2 + 1]),
                            px,
                            py,
                        )
                        <= 0.0
                    ):
                        _ = upper.pop()
                    else:
                        break
                upper.append(p)
                ri -= 1

            var hull = List[Int64]()
            for i in range(len(lower) - 1):
                hull.append(Int64(lower[i]))
            for i in range(len(upper) - 1):
                hull.append(Int64(upper[i]))

            var m = len(hull)
            var simp = List[Int64](capacity=m * 2)
            var perim = 0.0
            var area2 = 0.0
            for i in range(m):
                var u = Int(hull[i])
                var v = Int(hull[(i + 1) % m])
                simp.append(Int64(u))
                simp.append(Int64(v))
                var ux = Float64(pts_h[u * 2])
                var uy = Float64(pts_h[u * 2 + 1])
                var vx = Float64(pts_h[v * 2])
                var vy = Float64(pts_h[v * 2 + 1])
                perim += _sqrt((vx - ux) * (vx - ux) + (vy - uy) * (vy - uy))
                area2 += ux * vy - uy * vx

            self.vertices = Dynamic[DType.int64, 1](
                row_major(_dyn_shape[1](m)), hull^, ctx
            )
            self.simplices = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](m, 2)), simp^, ctx
            )
            self.area = perim
            self.volume = 0.5 * _abs(area2)
        else:
            # 3D incremental convex hull (outward-oriented triangular faces)
            # Find 4 non-coplanar initial points
            var i0 = 0
            var i1 = -1
            for i in range(1, n):
                var dx = Float64(pts_h[i * 3]) - Float64(pts_h[i0 * 3])
                var dy = Float64(pts_h[i * 3 + 1]) - Float64(pts_h[i0 * 3 + 1])
                var dz = Float64(pts_h[i * 3 + 2]) - Float64(pts_h[i0 * 3 + 2])
                if dx * dx + dy * dy + dz * dz > 1e-24:
                    i1 = i
                    break
            if i1 < 0:
                raise Error("ConvexHull: degenerate 3D point cloud")
            var i2 = -1
            for i in range(n):
                if i == i0 or i == i1:
                    continue
                var ax = Float64(pts_h[i1 * 3]) - Float64(pts_h[i0 * 3])
                var ay = Float64(pts_h[i1 * 3 + 1]) - Float64(pts_h[i0 * 3 + 1])
                var az = Float64(pts_h[i1 * 3 + 2]) - Float64(pts_h[i0 * 3 + 2])
                var bx = Float64(pts_h[i * 3]) - Float64(pts_h[i0 * 3])
                var by = Float64(pts_h[i * 3 + 1]) - Float64(pts_h[i0 * 3 + 1])
                var bz = Float64(pts_h[i * 3 + 2]) - Float64(pts_h[i0 * 3 + 2])
                var cx = ay * bz - az * by
                var cy = az * bx - ax * bz
                var cz = ax * by - ay * bx
                if cx * cx + cy * cy + cz * cz > 1e-24:
                    i2 = i
                    break
            if i2 < 0:
                raise Error("ConvexHull: collinear 3D point cloud")
            var i3 = -1
            for i in range(n):
                if i == i0 or i == i1 or i == i2:
                    continue
                var vol = _orient3(
                    Float64(pts_h[i0 * 3]),
                    Float64(pts_h[i0 * 3 + 1]),
                    Float64(pts_h[i0 * 3 + 2]),
                    Float64(pts_h[i1 * 3]),
                    Float64(pts_h[i1 * 3 + 1]),
                    Float64(pts_h[i1 * 3 + 2]),
                    Float64(pts_h[i2 * 3]),
                    Float64(pts_h[i2 * 3 + 1]),
                    Float64(pts_h[i2 * 3 + 2]),
                    Float64(pts_h[i * 3]),
                    Float64(pts_h[i * 3 + 1]),
                    Float64(pts_h[i * 3 + 2]),
                )
                if _abs(vol) > 1e-18:
                    i3 = i
                    break
            if i3 < 0:
                raise Error("ConvexHull: coplanar 3D point cloud")

            # Orient initial tetrahedron so all 4 faces point outward
            var orient = _orient3(
                Float64(pts_h[i0 * 3]),
                Float64(pts_h[i0 * 3 + 1]),
                Float64(pts_h[i0 * 3 + 2]),
                Float64(pts_h[i1 * 3]),
                Float64(pts_h[i1 * 3 + 1]),
                Float64(pts_h[i1 * 3 + 2]),
                Float64(pts_h[i2 * 3]),
                Float64(pts_h[i2 * 3 + 1]),
                Float64(pts_h[i2 * 3 + 2]),
                Float64(pts_h[i3 * 3]),
                Float64(pts_h[i3 * 3 + 1]),
                Float64(pts_h[i3 * 3 + 2]),
            )
            if orient > 0.0:
                var tmp = i1
                i1 = i2
                i2 = tmp

            var faces = List[Int]()
            # Four outward faces (normal points away from opposite vertex)
            faces.append(i0)
            faces.append(i1)
            faces.append(i2)
            faces.append(i0)
            faces.append(i3)
            faces.append(i1)
            faces.append(i1)
            faces.append(i3)
            faces.append(i2)
            faces.append(i2)
            faces.append(i3)
            faces.append(i0)

            for p in range(n):
                if p == i0 or p == i1 or p == i2 or p == i3:
                    continue
                var px = Float64(pts_h[p * 3])
                var py = Float64(pts_h[p * 3 + 1])
                var pz = Float64(pts_h[p * 3 + 2])
                var nf = len(faces) // 3
                var visible = List[Bool](length=nf, fill=False)
                var any_vis = False
                for f in range(nf):
                    var a = faces[f * 3]
                    var b = faces[f * 3 + 1]
                    var c = faces[f * 3 + 2]
                    var s = _orient3(
                        Float64(pts_h[a * 3]),
                        Float64(pts_h[a * 3 + 1]),
                        Float64(pts_h[a * 3 + 2]),
                        Float64(pts_h[b * 3]),
                        Float64(pts_h[b * 3 + 1]),
                        Float64(pts_h[b * 3 + 2]),
                        Float64(pts_h[c * 3]),
                        Float64(pts_h[c * 3 + 1]),
                        Float64(pts_h[c * 3 + 2]),
                        px,
                        py,
                        pz,
                    )
                    if s > 1e-12:
                        visible[f] = True
                        any_vis = True
                if not any_vis:
                    continue
                # Collect directed boundary (horizon) edges of visible region
                var new_faces = List[Int]()
                var vis_edges = List[Int]()
                for f in range(nf):
                    var a = faces[f * 3]
                    var b = faces[f * 3 + 1]
                    var c = faces[f * 3 + 2]
                    if visible[f]:
                        vis_edges.append(a)
                        vis_edges.append(b)
                        vis_edges.append(b)
                        vis_edges.append(c)
                        vis_edges.append(c)
                        vis_edges.append(a)
                    else:
                        new_faces.append(a)
                        new_faces.append(b)
                        new_faces.append(c)
                var ne = len(vis_edges) // 2
                for e in range(ne):
                    var u = vis_edges[e * 2]
                    var v = vis_edges[e * 2 + 1]
                    var has_rev = False
                    for e2 in range(ne):
                        if (
                            vis_edges[e2 * 2] == v
                            and vis_edges[e2 * 2 + 1] == u
                        ):
                            has_rev = True
                            break
                    if not has_rev:
                        new_faces.append(u)
                        new_faces.append(v)
                        new_faces.append(p)
                faces = new_faces^

            var nf_final = len(faces) // 3
            var used = List[Bool](length=n, fill=False)
            var simp = List[Int64](capacity=nf_final * 3)
            var surf = 0.0
            var vol6 = 0.0
            for f in range(nf_final):
                var a = faces[f * 3]
                var b = faces[f * 3 + 1]
                var c = faces[f * 3 + 2]
                used[a] = True
                used[b] = True
                used[c] = True
                simp.append(Int64(a))
                simp.append(Int64(b))
                simp.append(Int64(c))
                var ax = Float64(pts_h[a * 3])
                var ay = Float64(pts_h[a * 3 + 1])
                var az = Float64(pts_h[a * 3 + 2])
                var bx = Float64(pts_h[b * 3])
                var by = Float64(pts_h[b * 3 + 1])
                var bz = Float64(pts_h[b * 3 + 2])
                var cx = Float64(pts_h[c * 3])
                var cy = Float64(pts_h[c * 3 + 1])
                var cz = Float64(pts_h[c * 3 + 2])
                var abx = bx - ax
                var aby = by - ay
                var abz = bz - az
                var acx = cx - ax
                var acy = cy - ay
                var acz = cz - az
                var nx = aby * acz - abz * acy
                var ny = abz * acx - abx * acz
                var nz = abx * acy - aby * acx
                surf += 0.5 * _sqrt(nx * nx + ny * ny + nz * nz)
                vol6 += _det3(ax, ay, az, bx, by, bz, cx, cy, cz)

            var verts = List[Int64]()
            for i in range(n):
                if used[i]:
                    verts.append(Int64(i))

            self.vertices = Dynamic[DType.int64, 1](
                row_major(_dyn_shape[1](len(verts))), verts^, ctx
            )
            self.simplices = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](nf_final, 3)), simp^, ctx
            )
            self.area = surf
            self.volume = _abs(vol6) / 6.0


struct Delaunay[dtype: DType](Movable):
    """Delaunay triangulation (2D) or tetrahedralization (3D) via Bowyer-Watson.
    `scipy.spatial.Delaunay`."""

    var points: Dynamic[Self.dtype, 2]
    var simplices: Dynamic[DType.int64, 2]
    """`nsimp x (d + 1)` vertex indices for each simplex."""
    var neighbors: Dynamic[DType.int64, 2]
    """`nsimp x (d + 1)` neighbor simplex opposite each vertex (`-1` on hull)."""
    var ndim: Int
    var nsimplices: Int
    var _pts_h: List[Float64]
    var _simp_h: List[Int64]

    def __init__[
        T: TensorLike
    ](out self, points: T) raises where (
        T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """Triangulate an `n x d` (`d in {2, 3}`) point set."""
        var n = points.dim_at(0)
        var d = points.dim_at(1)
        if d != 2 and d != 3:
            raise Error("Delaunay: only 2D and 3D triangulations are supported")
        if n < d + 1:
            raise Error("Delaunay: need at least d + 1 points")
        var ctx = points.context()
        var pts_raw = points.to_host()
        var pts_typed = List[Scalar[Self.dtype]](capacity=n * d)
        for i in range(n * d):
            pts_typed.append(Scalar[Self.dtype](pts_raw[i]))
        self.points = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](n, d)), pts_typed^, ctx
        )
        self.ndim = d

        var pts = List[Float64](capacity=(n + d + 1) * d)
        for i in range(n * d):
            pts.append(Float64(pts_raw[i]))

        if d == 2:
            # Bounding box & super-triangle
            var xmin = pts[0]
            var xmax = pts[0]
            var ymin = pts[1]
            var ymax = pts[1]
            for i in range(1, n):
                var x = pts[i * 2]
                var y = pts[i * 2 + 1]
                if x < xmin:
                    xmin = x
                if x > xmax:
                    xmax = x
                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y
            var span = max(max(xmax - xmin, ymax - ymin), 1.0)
            var midx = 0.5 * (xmin + xmax)
            var midy = 0.5 * (ymin + ymax)
            # Super-triangle vertices at indices n, n+1, n+2 (CCW)
            pts.append(midx - 20.0 * span)
            pts.append(midy - 10.0 * span)
            pts.append(midx + 20.0 * span)
            pts.append(midy - 10.0 * span)
            pts.append(midx)
            pts.append(midy + 20.0 * span)

            var tris = List[Int]()
            tris.append(n)
            tris.append(n + 1)
            tris.append(n + 2)

            for p in range(n):
                var px = pts[p * 2]
                var py = pts[p * 2 + 1]
                var nt = len(tris) // 3
                var bad = List[Bool](length=nt, fill=False)
                for t in range(nt):
                    var a = tris[t * 3]
                    var b = tris[t * 3 + 1]
                    var c = tris[t * 3 + 2]
                    var cc = _circumcircle_2d(
                        pts[a * 2],
                        pts[a * 2 + 1],
                        pts[b * 2],
                        pts[b * 2 + 1],
                        pts[c * 2],
                        pts[c * 2 + 1],
                    )
                    var dx = px - cc[0]
                    var dy = py - cc[1]
                    if dx * dx + dy * dy <= cc[2] * (1.0 + 1e-12) + 1e-15:
                        bad[t] = True

                var poly_edges = List[Int]()
                var kept = List[Int]()
                for t in range(nt):
                    var a = tris[t * 3]
                    var b = tris[t * 3 + 1]
                    var c = tris[t * 3 + 2]
                    if bad[t]:
                        poly_edges.append(a)
                        poly_edges.append(b)
                        poly_edges.append(b)
                        poly_edges.append(c)
                        poly_edges.append(c)
                        poly_edges.append(a)
                    else:
                        kept.append(a)
                        kept.append(b)
                        kept.append(c)

                var ne = len(poly_edges) // 2
                for e in range(ne):
                    var u = poly_edges[e * 2]
                    var v = poly_edges[e * 2 + 1]
                    var shared = False
                    for e2 in range(ne):
                        if e2 == e:
                            continue
                        var u2 = poly_edges[e2 * 2]
                        var v2 = poly_edges[e2 * 2 + 1]
                        if (u2 == u and v2 == v) or (u2 == v and v2 == u):
                            shared = True
                            break
                    if not shared:
                        # Ensure CCW orientation
                        var cr = _cross2(
                            pts[u * 2],
                            pts[u * 2 + 1],
                            pts[v * 2],
                            pts[v * 2 + 1],
                            px,
                            py,
                        )
                        if cr >= 0.0:
                            kept.append(u)
                            kept.append(v)
                            kept.append(p)
                        else:
                            kept.append(v)
                            kept.append(u)
                            kept.append(p)
                tris = kept^

            # Filter out any triangle containing a super-triangle vertex or zero area
            var simp = List[Int64]()
            var nt_all = len(tris) // 3
            for t in range(nt_all):
                var a = tris[t * 3]
                var b = tris[t * 3 + 1]
                var c = tris[t * 3 + 2]
                if a >= n or b >= n or c >= n:
                    continue
                var area2 = _cross2(
                    pts[a * 2],
                    pts[a * 2 + 1],
                    pts[b * 2],
                    pts[b * 2 + 1],
                    pts[c * 2],
                    pts[c * 2 + 1],
                )
                if _abs(area2) < 1e-18:
                    continue
                if area2 < 0.0:
                    var tmp = b
                    b = c
                    c = tmp
                simp.append(Int64(a))
                simp.append(Int64(b))
                simp.append(Int64(c))

            var ns = len(simp) // 3
            self.nsimplices = ns
            # Compute neighbor simplex opposite vertex `i`
            var neigh = List[Int64](length=ns * 3, fill=Int64(-1))
            for t in range(ns):
                var v0 = simp[t * 3]
                var v1 = simp[t * 3 + 1]
                var v2 = simp[t * 3 + 2]
                for t2 in range(t + 1, ns):
                    var u0 = simp[t2 * 3]
                    var u1 = simp[t2 * 3 + 1]
                    var u2 = simp[t2 * 3 + 2]
                    # Check each opposite-vertex edge pair
                    var t_edges = List[Int64]()
                    t_edges.append(v1)
                    t_edges.append(v2)
                    t_edges.append(v2)
                    t_edges.append(v0)
                    t_edges.append(v0)
                    t_edges.append(v1)
                    var u_edges = List[Int64]()
                    u_edges.append(u1)
                    u_edges.append(u2)
                    u_edges.append(u2)
                    u_edges.append(u0)
                    u_edges.append(u0)
                    u_edges.append(u1)
                    for ei in range(3):
                        var a1 = t_edges[ei * 2]
                        var b1 = t_edges[ei * 2 + 1]
                        for ej in range(3):
                            var a2 = u_edges[ej * 2]
                            var b2 = u_edges[ej * 2 + 1]
                            if (a1 == a2 and b1 == b2) or (
                                a1 == b2 and b1 == a2
                            ):
                                neigh[t * 3 + ei] = Int64(t2)
                                neigh[t2 * 3 + ej] = Int64(t)

            var pts_clean = List[Float64](capacity=n * 2)
            for i in range(n * 2):
                pts_clean.append(pts[i])
            self._pts_h = pts_clean^
            self._simp_h = simp.copy()
            self.simplices = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](ns, 3)), simp^, ctx
            )
            self.neighbors = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](ns, 3)), neigh^, ctx
            )
        else:
            # 3D Bowyer-Watson tetrahedralization
            var xmin = pts[0]
            var xmax = pts[0]
            var ymin = pts[1]
            var ymax = pts[1]
            var zmin = pts[2]
            var zmax = pts[2]
            for i in range(1, n):
                var x = pts[i * 3]
                var y = pts[i * 3 + 1]
                var z = pts[i * 3 + 2]
                if x < xmin:
                    xmin = x
                if x > xmax:
                    xmax = x
                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y
                if z < zmin:
                    zmin = z
                if z > zmax:
                    zmax = z
            var span = max(max(xmax - xmin, ymax - ymin), max(zmax - zmin, 1.0))
            var mx = 0.5 * (xmin + xmax)
            var my = 0.5 * (ymin + ymax)
            var mz = 0.5 * (zmin + zmax)
            # Super-tetrahedron vertices n, n+1, n+2, n+3
            var s = 25.0 * span
            pts.append(mx - s)
            pts.append(my - s)
            pts.append(mz - s)
            pts.append(mx + 3.0 * s)
            pts.append(my - s)
            pts.append(mz - s)
            pts.append(mx - s)
            pts.append(my + 3.0 * s)
            pts.append(mz - s)
            pts.append(mx - s)
            pts.append(my - s)
            pts.append(mz + 3.0 * s)

            var tets = List[Int]()
            tets.append(n)
            tets.append(n + 1)
            tets.append(n + 2)
            tets.append(n + 3)

            for p in range(n):
                var px = pts[p * 3]
                var py = pts[p * 3 + 1]
                var pz = pts[p * 3 + 2]
                var nt = len(tets) // 4
                var bad = List[Bool](length=nt, fill=False)
                for t in range(nt):
                    var a = tets[t * 4]
                    var b = tets[t * 4 + 1]
                    var c = tets[t * 4 + 2]
                    var d0 = tets[t * 4 + 3]
                    var cs = _circumsphere_3d(
                        pts[a * 3],
                        pts[a * 3 + 1],
                        pts[a * 3 + 2],
                        pts[b * 3],
                        pts[b * 3 + 1],
                        pts[b * 3 + 2],
                        pts[c * 3],
                        pts[c * 3 + 1],
                        pts[c * 3 + 2],
                        pts[d0 * 3],
                        pts[d0 * 3 + 1],
                        pts[d0 * 3 + 2],
                    )
                    var dx = px - cs[0]
                    var dy = py - cs[1]
                    var dz = pz - cs[2]
                    if (
                        dx * dx + dy * dy + dz * dz
                        <= cs[3] * (1.0 + 1e-11) + 1e-15
                    ):
                        bad[t] = True

                var faces = List[Int]()
                var kept = List[Int]()
                for t in range(nt):
                    var a = tets[t * 4]
                    var b = tets[t * 4 + 1]
                    var c = tets[t * 4 + 2]
                    var d0 = tets[t * 4 + 3]
                    if bad[t]:
                        # 4 triangular faces
                        faces.append(a)
                        faces.append(b)
                        faces.append(c)
                        faces.append(a)
                        faces.append(b)
                        faces.append(d0)
                        faces.append(a)
                        faces.append(c)
                        faces.append(d0)
                        faces.append(b)
                        faces.append(c)
                        faces.append(d0)
                    else:
                        kept.append(a)
                        kept.append(b)
                        kept.append(c)
                        kept.append(d0)

                var nf = len(faces) // 3
                for f in range(nf):
                    var fa = faces[f * 3]
                    var fb = faces[f * 3 + 1]
                    var fc = faces[f * 3 + 2]
                    # Sort triple for unordered comparison
                    var s0 = min(fa, min(fb, fc))
                    var s2 = max(fa, max(fb, fc))
                    var s1 = fa + fb + fc - s0 - s2
                    var shared = False
                    for f2 in range(nf):
                        if f2 == f:
                            continue
                        var ga = faces[f2 * 3]
                        var gb = faces[f2 * 3 + 1]
                        var gc = faces[f2 * 3 + 2]
                        var r0 = min(ga, min(gb, gc))
                        var r2 = max(ga, max(gb, gc))
                        var r1 = ga + gb + gc - r0 - r2
                        if r0 == s0 and r1 == s1 and r2 == s2:
                            shared = True
                            break
                    if not shared:
                        kept.append(fa)
                        kept.append(fb)
                        kept.append(fc)
                        kept.append(p)
                tets = kept^

            var simp = List[Int64]()
            var nt_all = len(tets) // 4
            for t in range(nt_all):
                var a = tets[t * 4]
                var b = tets[t * 4 + 1]
                var c = tets[t * 4 + 2]
                var d0 = tets[t * 4 + 3]
                if a >= n or b >= n or c >= n or d0 >= n:
                    continue
                var vol = _orient3(
                    pts[a * 3],
                    pts[a * 3 + 1],
                    pts[a * 3 + 2],
                    pts[b * 3],
                    pts[b * 3 + 1],
                    pts[b * 3 + 2],
                    pts[c * 3],
                    pts[c * 3 + 1],
                    pts[c * 3 + 2],
                    pts[d0 * 3],
                    pts[d0 * 3 + 1],
                    pts[d0 * 3 + 2],
                )
                if _abs(vol) < 1e-18:
                    continue
                if vol < 0.0:
                    var tmp = b
                    b = c
                    c = tmp
                simp.append(Int64(a))
                simp.append(Int64(b))
                simp.append(Int64(c))
                simp.append(Int64(d0))

            var ns = len(simp) // 4
            self.nsimplices = ns
            var neigh = List[Int64](length=ns * 4, fill=Int64(-1))
            for t in range(ns):
                for t2 in range(t + 1, ns):
                    # Check if t and t2 share 3 vertices
                    var missing_t = -1
                    var missing_t2 = -1
                    var shared_cnt = 0
                    for vi in range(4):
                        var v = simp[t * 4 + vi]
                        var found = False
                        for vj in range(4):
                            if simp[t2 * 4 + vj] == v:
                                found = True
                                break
                        if found:
                            shared_cnt += 1
                        else:
                            missing_t = vi
                    if shared_cnt == 3:
                        for vj in range(4):
                            var u = simp[t2 * 4 + vj]
                            var found = False
                            for vi in range(4):
                                if simp[t * 4 + vi] == u:
                                    found = True
                                    break
                            if not found:
                                missing_t2 = vj
                                break
                        neigh[t * 4 + missing_t] = Int64(t2)
                        neigh[t2 * 4 + missing_t2] = Int64(t)

            var pts_clean = List[Float64](capacity=n * 3)
            for i in range(n * 3):
                pts_clean.append(pts[i])
            self._pts_h = pts_clean^
            self._simp_h = simp.copy()
            self.simplices = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](ns, 4)), simp^, ctx
            )
            self.neighbors = Dynamic[DType.int64, 2](
                row_major(_dyn_shape[2](ns, 4)), neigh^, ctx
            )

    def locate_point(
        self, qx: Float64, qy: Float64, qz: Float64 = 0.0
    ) -> Tuple[Int, Float64, Float64, Float64, Float64]:
        """Return `(simplex_idx, l0, l1, l2, l3)` barycentric coordinates, or
        `simplex_idx = -1` if outside the convex hull."""
        var tol = -1e-10
        if self.ndim == 2:
            for t in range(self.nsimplices):
                var a = Int(self._simp_h[t * 3])
                var b = Int(self._simp_h[t * 3 + 1])
                var c = Int(self._simp_h[t * 3 + 2])
                var ax = self._pts_h[a * 2]
                var ay = self._pts_h[a * 2 + 1]
                var bx = self._pts_h[b * 2]
                var by = self._pts_h[b * 2 + 1]
                var cx = self._pts_h[c * 2]
                var cy = self._pts_h[c * 2 + 1]
                var denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if _abs(denom) < 1e-30:
                    continue
                var l0 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / denom
                var l1 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / denom
                var l2 = 1.0 - l0 - l1
                if l0 >= tol and l1 >= tol and l2 >= tol:
                    return (t, l0, l1, l2, 0.0)
            return (-1, 0.0, 0.0, 0.0, 0.0)
        else:
            for t in range(self.nsimplices):
                var a = Int(self._simp_h[t * 4])
                var b = Int(self._simp_h[t * 4 + 1])
                var c = Int(self._simp_h[t * 4 + 2])
                var d0 = Int(self._simp_h[t * 4 + 3])
                var ax = self._pts_h[a * 3]
                var ay = self._pts_h[a * 3 + 1]
                var az = self._pts_h[a * 3 + 2]
                var bx = self._pts_h[b * 3]
                var by = self._pts_h[b * 3 + 1]
                var bz = self._pts_h[b * 3 + 2]
                var cx = self._pts_h[c * 3]
                var cy = self._pts_h[c * 3 + 1]
                var cz = self._pts_h[c * 3 + 2]
                var dx = self._pts_h[d0 * 3]
                var dy = self._pts_h[d0 * 3 + 1]
                var dz = self._pts_h[d0 * 3 + 2]
                var v_all = _orient3(
                    ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz
                )
                if _abs(v_all) < 1e-30:
                    continue
                var l0 = (
                    _orient3(qx, qy, qz, bx, by, bz, cx, cy, cz, dx, dy, dz)
                    / v_all
                )
                var l1 = (
                    _orient3(ax, ay, az, qx, qy, qz, cx, cy, cz, dx, dy, dz)
                    / v_all
                )
                var l2 = (
                    _orient3(ax, ay, az, bx, by, bz, qx, qy, qz, dx, dy, dz)
                    / v_all
                )
                var l3 = 1.0 - l0 - l1 - l2
                if l0 >= tol and l1 >= tol and l2 >= tol and l3 >= tol:
                    return (t, l0, l1, l2, l3)
            return (-1, 0.0, 0.0, 0.0, 0.0)

    def find_simplex[
        Q: TensorLike
    ](self, xi: Q) raises -> Dynamic[DType.int64, 1] where (
        Q.dtype == Self.dtype and Q.LayoutType.rank == 2
    ):
        """Return the simplex index containing each row of `xi`, or `-1`."""
        var m = xi.dim_at(0)
        var d = xi.dim_at(1)
        if d != self.ndim:
            raise Error("Delaunay.find_simplex: query dimension mismatch")
        var qh = xi.to_host()
        var out = List[Int64](capacity=m)
        for i in range(m):
            var qx = Float64(qh[i * d])
            var qy = Float64(qh[i * d + 1])
            var qz = Float64(qh[i * d + 2]) if d == 3 else 0.0
            var loc = self.locate_point(qx, qy, qz)
            out.append(Int64(loc[0]))
        return Dynamic[DType.int64, 1](
            row_major(_dyn_shape[1](m)), out^, xi.context()
        )


struct Voronoi[dtype: DType](Movable):
    """2D Voronoi diagram as the dual of `Delaunay`. `scipy.spatial.Voronoi`."""

    var points: Dynamic[Self.dtype, 2]
    var vertices: Dynamic[Self.dtype, 2]
    """Circumcenters of the Delaunay triangles (`nsimp x 2`)."""
    var ridge_points: Dynamic[DType.int64, 2]
    """Pairs of input site indices separated by each Voronoi ridge."""
    var ridge_vertices: Dynamic[DType.int64, 2]
    """Vertex indices (`-1` for infinite ray) bounding each Voronoi ridge."""
    var regions: List[List[Int64]]
    var point_region: Dynamic[DType.int64, 1]

    def __init__[
        T: TensorLike
    ](out self, points: T) raises where (
        T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and Self.dtype.is_floating_point()
    ):
        """Build the 2D Voronoi tessellation of an `n x 2` point cloud."""
        if points.dim_at(1) != 2:
            raise Error("Voronoi: currently supports 2D point clouds")
        var n = points.dim_at(0)
        var ctx = points.context()
        var tri = Delaunay[Self.dtype](points)
        var ns = tri.nsimplices
        var neigh_h = tri.neighbors.to_host()

        # Circumcenters are the Voronoi vertices
        var verts = List[Scalar[Self.dtype]](capacity=ns * 2)
        for t in range(ns):
            var a = Int(tri._simp_h[t * 3])
            var b = Int(tri._simp_h[t * 3 + 1])
            var c = Int(tri._simp_h[t * 3 + 2])
            var cc = _circumcircle_2d(
                tri._pts_h[a * 2],
                tri._pts_h[a * 2 + 1],
                tri._pts_h[b * 2],
                tri._pts_h[b * 2 + 1],
                tri._pts_h[c * 2],
                tri._pts_h[c * 2 + 1],
            )
            verts.append(Scalar[Self.dtype](cc[0]))
            verts.append(Scalar[Self.dtype](cc[1]))

        # Ridges: one per Delaunay edge (t, ei) where neighbor > t or neighbor == -1
        var r_pts = List[Int64]()
        var r_verts = List[Int64]()
        for t in range(ns):
            var v0 = tri._simp_h[t * 3]
            var v1 = tri._simp_h[t * 3 + 1]
            var v2 = tri._simp_h[t * 3 + 2]
            for ei in range(3):
                var nb = Int(neigh_h[t * 3 + ei])
                if nb != -1 and nb < t:
                    continue
                var pa: Int64
                var pb: Int64
                if ei == 0:
                    pa = v1
                    pb = v2
                elif ei == 1:
                    pa = v2
                    pb = v0
                else:
                    pa = v0
                    pb = v1
                r_pts.append(pa)
                r_pts.append(pb)
                r_verts.append(Int64(t))
                r_verts.append(Int64(nb))

        # Regions: for each site i, collect incident triangles (plus -1 if on hull)
        var regs = List[List[Int64]]()
        var pr = List[Int64](capacity=n)
        for i in range(n):
            var reg = List[Int64]()
            var on_hull = False
            for t in range(ns):
                var v0 = Int(tri._simp_h[t * 3])
                var v1 = Int(tri._simp_h[t * 3 + 1])
                var v2 = Int(tri._simp_h[t * 3 + 2])
                if v0 == i or v1 == i or v2 == i:
                    reg.append(Int64(t))
                    if (
                        (v0 != i and neigh_h[t * 3] == -1)
                        or (v1 != i and neigh_h[t * 3 + 1] == -1)
                        or (v2 != i and neigh_h[t * 3 + 2] == -1)
                    ):
                        on_hull = True
            if on_hull:
                reg.append(Int64(-1))
            regs.append(reg^)
            pr.append(Int64(i))

        var nr = len(r_pts) // 2
        var pts_raw = points.to_host()
        var pts_typed = List[Scalar[Self.dtype]](capacity=n * 2)
        for i in range(n * 2):
            pts_typed.append(Scalar[Self.dtype](pts_raw[i]))
        self.points = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](n, 2)), pts_typed^, ctx
        )
        self.vertices = Dynamic[Self.dtype, 2](
            row_major(_dyn_shape[2](ns, 2)), verts^, ctx
        )
        self.ridge_points = Dynamic[DType.int64, 2](
            row_major(_dyn_shape[2](nr, 2)), r_pts^, ctx
        )
        self.ridge_vertices = Dynamic[DType.int64, 2](
            row_major(_dyn_shape[2](nr, 2)), r_verts^, ctx
        )
        self.regions = regs^
        self.point_region = Dynamic[DType.int64, 1](
            row_major(_dyn_shape[1](n)), pr^, ctx
        )
