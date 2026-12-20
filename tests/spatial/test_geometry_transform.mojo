"""Tests for `ConvexHull`, `Delaunay`, `Voronoi`, `Rotation`, `Slerp`, and
`KDTree` Minkowski p-norm / `query_pairs` / `count_neighbors`."""

from std.collections import Array
from layout.layout import row_major
from std.math import cos, inf, pi, sin, sqrt
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Static, _dyn_shape, _same_order, asarray
from numax.spatial import (
    ConvexHull,
    Delaunay,
    KDTree,
    Rotation,
    Slerp,
    Voronoi,
)

comptime f64 = DType.float64


def test_convex_hull_2d() raises:
    # Unit square [0,2]x[0,3] plus interior points.
    var pts = Static[f64, 7, 2](
        [
            0.0,
            0.0,
            2.0,
            0.0,
            2.0,
            3.0,
            0.0,
            3.0,
            1.0,
            1.5,
            0.5,
            0.5,
            1.5,
            2.0,
        ]
    )
    var hull = ConvexHull[f64](pts)
    assert_equal(hull.vertices.size(), 4)
    assert_almost_equal(hull.volume, 6.0, atol=1e-12)
    assert_almost_equal(hull.area, 10.0, atol=1e-12)


def test_convex_hull_3d() raises:
    # Unit cube [0,1]^3 plus center point (0.5, 0.5, 0.5).
    var pts = Static[f64, 9, 3](
        [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.5,
            0.5,
            0.5,
        ]
    )
    var hull = ConvexHull[f64](pts)
    assert_equal(hull.vertices.size(), 8)
    assert_almost_equal(hull.volume, 1.0, atol=1e-10)
    assert_almost_equal(hull.area, 6.0, atol=1e-10)


def test_delaunay_2d_and_find_simplex() raises:
    # 5 points: unit square + center -> 4 triangles.
    var pts = Static[f64, 5, 2](
        [
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.5,
            0.5,
        ]
    )
    var tri = Delaunay[f64](pts)
    assert_equal(tri.nsimplices, 4)
    # Verify total area of triangles equals 1.0.
    var sh = tri.simplices.to_host()
    var ph = pts.to_host()
    var total_area = 0.0
    for t in range(tri.nsimplices):
        var i0 = Int(sh[3 * t])
        var i1 = Int(sh[3 * t + 1])
        var i2 = Int(sh[3 * t + 2])
        var ax = ph[2 * i1] - ph[2 * i0]
        var ay = ph[2 * i1 + 1] - ph[2 * i0 + 1]
        var bx = ph[2 * i2] - ph[2 * i0]
        var by = ph[2 * i2 + 1] - ph[2 * i0 + 1]
        total_area += 0.5 * abs(ax * by - ay * bx)
    assert_almost_equal(total_area, 1.0, atol=1e-12)

    # find_simplex: interior points >= 0, exterior points == -1.
    var q = Static[f64, 3, 2]([0.25, 0.1, 0.9, 0.5, 2.0, 2.0])
    var idx = tri.find_simplex(q).to_host()
    assert_true(idx[0] >= 0)
    assert_true(idx[1] >= 0)
    assert_equal(Int(idx[2]), -1)

    # Verify neighbor symmetry: if neighbor of t across face f is u >= 0, then u lists t.
    var nh = tri.neighbors.to_host()
    for t in range(tri.nsimplices):
        for f in range(3):
            var u = Int(nh[3 * t + f])
            if u >= 0:
                var back = False
                for g in range(3):
                    if Int(nh[3 * u + g]) == t:
                        back = True
                assert_true(back)


def test_delaunay_3d() raises:
    # Regular-ish 3D cube vertices + center -> volume == 1.0.
    var pts = Static[f64, 9, 3](
        [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.5,
            0.5,
            0.5,
        ]
    )
    var tri = Delaunay[f64](pts)
    assert_true(tri.nsimplices >= 12)
    var q = Static[f64, 2, 3]([0.2, 0.3, 0.4, 2.0, 2.0, 2.0])
    var idx = tri.find_simplex(q).to_host()
    assert_true(idx[0] >= 0)
    assert_equal(Int(idx[1]), -1)


def test_voronoi_2d() raises:
    var pts = Static[f64, 5, 2](
        [
            0.0,
            0.0,
            2.0,
            0.0,
            2.0,
            2.0,
            0.0,
            2.0,
            1.0,
            1.0,
        ]
    )
    var vor = Voronoi[f64](pts)
    # 4 Delaunay triangles -> 4 circumcenters; each is equidistant to its 3 sites.
    assert_equal(vor.vertices.dim_at(0), 4)
    assert_true(vor.ridge_points.dim_at(0) >= 4)
    # Center point (index 4) has a bounded Voronoi cell (no -1 in its region).
    var reg_idx = vor.point_region[4]
    assert_true(len(vor.regions[reg_idx]) == 4)
    for k in range(len(vor.regions[reg_idx])):
        assert_true(vor.regions[reg_idx][k] >= 0)


def test_rotation_and_slerp() raises:
    # 90-degree rotation around z maps (1, 0, 0) -> (0, 1, 0).
    var rz = Rotation.from_euler("xyz", [0.0, 0.0, pi / 2.0])
    var v = rz.apply([1.0, 0.0, 0.0])
    assert_almost_equal(v[0], 0.0, atol=1e-12)
    assert_almost_equal(v[1], 1.0, atol=1e-12)
    assert_almost_equal(v[2], 0.0, atol=1e-12)

    # Round-trips: matrix, rotvec, euler, quat, inverse.
    var r = Rotation.from_euler("zyx", [0.4, -0.3, 0.7])
    var m = r.as_matrix()
    var r_m = Rotation.from_matrix(m)
    var rv = r.as_rotvec()
    var r_rv = Rotation.from_rotvec(rv)
    var p0 = r.apply([1.2, -0.5, 2.3])
    var pm = r_m.apply([1.2, -0.5, 2.3])
    var prv = r_rv.apply([1.2, -0.5, 2.3])
    for c in range(3):
        assert_almost_equal(p0[c], pm[c], atol=1e-12)
        assert_almost_equal(p0[c], prv[c], atol=1e-12)

    # Composition and inverse: r * r.inv() == identity.
    var id_r = r * r.inv()
    assert_almost_equal(id_r.magnitude(), 0.0, atol=1e-12)

    # Batch apply on Tensor.
    var vecs = Static[f64, 2, 3]([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    var rot_vecs = rz.apply(vecs).to_host()
    assert_almost_equal(rot_vecs[0], 0.0, atol=1e-12)
    assert_almost_equal(rot_vecs[1], 1.0, atol=1e-12)
    assert_almost_equal(rot_vecs[2], 0.0, atol=1e-12)
    assert_almost_equal(rot_vecs[3], -1.0, atol=1e-12)
    assert_almost_equal(rot_vecs[4], 0.0, atol=1e-12)
    assert_almost_equal(rot_vecs[5], 0.0, atol=1e-12)

    # Slerp halfway between identity and 90-deg z rotation is 45-deg z rotation.
    var times: List[Float64] = [0.0, 1.0]
    var rots = List[Rotation]()
    rots.append(Rotation.identity())
    rots.append(rz.copy())
    var slerp = Slerp(times^, rots^)
    var r_mid = slerp(0.5)
    assert_almost_equal(r_mid.magnitude(), pi / 4.0, atol=1e-12)
    var vm = r_mid.apply([1.0, 0.0, 0.0])
    var s2 = sqrt(0.5)
    assert_almost_equal(vm[0], s2, atol=1e-12)
    assert_almost_equal(vm[1], s2, atol=1e-12)
    assert_almost_equal(vm[2], 0.0, atol=1e-12)


def test_kdtree_pnorm_pairs_and_count_neighbors() raises:
    var pts = Static[f64, 4, 2](
        [
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
        ]
    )
    var tree = KDTree[f64](pts)
    # L1 (p=1): distance from (0,0) to (1,1) is 2.0; L2 is sqrt(2); Linf is 1.0.
    var q = Static[f64, 1, 2]([0.0, 0.0])
    var q1 = tree.query[4](q, p=1.0).distances.to_host()
    assert_almost_equal(q1[3], 2.0, atol=1e-12)
    var qinf = tree.query[4](q, p=inf[f64]()).distances.to_host()
    assert_almost_equal(qinf[3], 1.0, atol=1e-12)

    # query_pairs at r=1.0 under L2 -> 4 edges of unit square.
    var pairs = tree.query_pairs(1.0, p=2.0)
    assert_equal(pairs.dim_at(0), 4)
    # Under L_inf at r=1.0 -> all 6 pairs!
    var pairs_inf = tree.query_pairs(1.0, p=inf[f64]())
    assert_equal(pairs_inf.dim_at(0), 6)

    # count_neighbors against itself at r=1.0 (L2): 4 self + 8 edge pairs = 12.
    var other = KDTree[f64](pts)
    assert_equal(tree.count_neighbors(other, 1.0, p=2.0), 12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
