---
title: Interpolation, spatial geometry, and clustering
section: Use-Case Guides
order: 6
summary: 1-D splines, N-D grid and scattered interpolation, pairwise distances, GPU KD-trees, convex hulls, Delaunay/Voronoi, 3-D rotations, and clustering with full examples.
---

# Interpolation, spatial geometry, and clustering

Three tightly connected subsystems handle data defined on grids or point clouds: `numax.interpolate` reconstructs continuous functions from samples, `numax.spatial` answers metric and geometric queries, and `numax.cluster` partitions observations into groups.

## Choosing an interpolator (`numax.interpolate`)

| Data geometry | Interpolator | Behavior and trade-offs |
|---|---|---|
| 1-D piecewise linear (fast, GPU-capable) | `interp(x, xp, fp)` | Vectorized `searchsorted` + gather in two launches |
| 1-D smooth $C^2$ spline | `CubicSpline[dtype, n]` | Non-uniform knots; `not-a-knot`, `natural`, or `clamped` BCs; supports `[nu=k]` derivatives and `.integrate` |
| 1-D shape-preserving (no overshoot) | `PchipInterpolator`, `Akima1DInterpolator`, `CubicHermiteSpline` | Monotone (`Pchip`) or outlier-resistant (`Akima`) with the same evaluation API |
| 1-D B-splines and polynomials | `BSpline`, `make_interp_spline`, `Chebyshev.fit`, `chebval`, `polyfit`, `polyval`, `horner`, `roots` | Arbitrary degree $k$ B-splines; numerically stable Chebyshev fits via QR `lstsq` |
| N-D rectilinear grid | `RegularGridInterpolator`, `interpn` | Multilinear and spline interpolation on tensor-product grids |
| N-D scattered points | `RBFInterpolator`, `NearestNDInterpolator`, `LinearNDInterpolator`, `CloughTocher2DInterpolator`, `griddata` | `griddata` supports `method="nearest"`, `"linear"` (Delaunay), and `"cubic"` (Clough-Tocher $C^1$) |

### Worked example: cubic, PCHIP, and Akima splines with derivatives

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

comptime dtype = DType.float64

def main() raises:
    var ctx = DeviceContext.cpu()
    var knots = Static[dtype, 5]([0.0, 1.0, 2.5, 4.0, 7.0], ctx)
    var samples = Static[dtype, 5]([1.0, 3.0, 2.0, 5.0, -1.0], ctx)
    var queries = Static[dtype, 4]([0.5, 2.0, 3.3, 5.5], ctx)

    # Not-a-knot C^2 cubic spline: values, 1st derivative, 2nd derivative, and integral
    var spline = CubicSpline(knots, samples)
    print("CubicSpline values :", spline(queries))
    print("CubicSpline d/dx   :", spline[nu=1](queries))
    print("CubicSpline d2/dx2 :", spline[nu=2](queries))
    print("Integral [0, 7]    :", spline.integrate(0.0, 7.0))

    # Monotone shape-preserving PCHIP and outlier-resistant Akima on the same knots
    var pchip = PchipInterpolator(
        Static[dtype, 5]([0.0, 1.0, 2.5, 4.0, 7.0], ctx),
        Static[dtype, 5]([1.0, 3.0, 2.0, 5.0, -1.0], ctx),
    )
    var akima = Akima1DInterpolator(
        Static[dtype, 5]([0.0, 1.0, 2.5, 4.0, 7.0], ctx),
        Static[dtype, 5]([1.0, 3.0, 2.0, 5.0, -1.0], ctx),
    )
    print("PCHIP values       :", pchip(queries))
    print("Akima values       :", akima(queries))
```

The `Array` tier of `numax.interpolate` (`ArrayCubicSpline`, `ArrayChebyshev`, `horner`) also accepts any `FloatLike` conformer when you need exact `Dual` derivatives with respect to query coordinates or coefficients.

## Spatial distances, KD-trees, geometry, and rotations (`numax.spatial`)

### Pairwise distances and nearest neighbors

- `cdist(XA, XB, metric=...)`, `pdist(X, metric=...)`, and `squareform` support seven metrics (Euclidean, squared Euclidean, Manhattan, Chebyshev, cosine, correlation, Minkowski) and run one lane per pair on the inputs' device.
- `KDTree` indexes point clouds in arbitrary dimension under Minkowski $p$-norms (`p=2` Euclidean, `p=1` Manhattan, `p=inf` Chebyshev). `query[count=k]` and `query_ball_point` execute as device kernels on GPU with one thread per query point; `query_pairs` and `count_neighbors` find all pairs within a radius.

### Computational geometry

- `ConvexHull(points)`: hull vertices, simplices, area, and volume.
- `Delaunay(points)`: Delaunay triangulation with `find_simplex` barycentric lookup (also backing `LinearNDInterpolator` and `CloughTocher2DInterpolator`).
- `Voronoi(points)`: Voronoi vertices, ridges, and regions dual to the Delaunay triangulation.

### 3-D rotations and spherical interpolation

- `Rotation` converts between quaternions (`from_quat`), rotation matrices (`from_matrix`), Euler angles (`from_euler`), and axis-angle rotation vectors (`from_rotvec`), supports composition and inversion, and applies rotations to batches of 3-D vectors via `.apply` on CPU or GPU.
- `Slerp` computes constant-angular-velocity spherical linear interpolation between keyframes.

## Clustering (`numax.cluster`)

- **Vector quantization and k-means:** `whiten` normalizes feature variance, `vq` assigns observations to the nearest centroid, and `kmeans` / `kmeans2` partition data using multiple random starts seeded through `numax.stats.Generator`. Each Lloyd iteration is a `cdist` GEMM plus `argmin`, so `kmeans2` runs on CPU or GPU.
- **Hierarchical agglomerative clustering:** `linkage` computes the dendrogram over a condensed `pdist` distance vector using all seven SciPy linkage criteria (`single`, `complete`, `average`, `weighted`, `centroid`, `median`, `ward`), `inconsistent` scores merge statistics, and `fcluster` cuts the tree into flat cluster labels by threshold or cluster count.

## End-to-end clustering and `KDTree` queries

**Source:** [`examples/intermediate/clustering.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/clustering.mojo)
**Run:** `pixi run example-clustering`

This complete example constructs three spiral point clouds of 40 points each centered at $(0, 0)$, $(6, 0)$, and $(3, 5)$, recovers the clusters two independent ways (`kmeans2` from a rough guess and Ward `linkage` + `fcluster` with no guess), verifies that both labelings agree up to label permutation, computes the condensed `pdist` length $n(n-1)/2$, and queries a `KDTree` for both 2-nearest neighbors and radius-1.0 balls around each true center:

```mojo
from std.math import cos, sin
from numax.core.tensor import Static
from numax.cluster import fcluster, kmeans2, linkage
from numax.spatial import KDTree, pdist

comptime dtype = DType.float64
comptime per_blob = 40
comptime n = 3 * per_blob


def blobs() raises -> Static[dtype, n, 2]:
    """Three deterministic spiral point clouds around (0,0), (6,0), and (3,5)."""
    var centers: List[Float64] = [0.0, 0.0, 6.0, 0.0, 3.0, 5.0]
    var values = List[Scalar[dtype]](capacity=2 * n)
    for c in range(3):
        for i in range(per_blob):
            var radius = 0.9 * Float64(i + 1) / Float64(per_blob)
            var angle = 2.39996 * Float64(i)
            values.append(Scalar[dtype](centers[2 * c] + radius * cos(angle)))
            values.append(Scalar[dtype](centers[2 * c + 1] + radius * sin(angle)))
    return Static[dtype, n, 2](values^)


def main() raises:
    var points = blobs()

    # 1. k-means clustering from a rough initial centroid guess
    var guess = Static[dtype, 3, 2]([1.0, 1.0, 5.0, 1.0, 2.0, 4.0])
    var km = kmeans2(points, guess)
    var centroids = km.centroid.to_host()
    print("kmeans2 centroids:")
    for c in range(3):
        print("  (", centroids[2 * c], ",", centroids[2 * c + 1], ")")

    # 2. Hierarchical Ward linkage + flat cluster cut (no initial guess required)
    var z = linkage(points, "ward")
    var flat = fcluster(z, 3.0, "maxclust").to_host()
    var labels = km.label.to_host()

    # Verify kmeans2 and Ward linkage produce the identical partition up to label renaming
    var mapping = List[Int](length=3, fill=-1)
    var agree = True
    for i in range(n):
        var k = Int(labels[i])
        var f = Int(flat[i])
        if mapping[k] < 0:
            mapping[k] = f
        elif mapping[k] != f:
            agree = False
    print("kmeans2 and Ward linkage agree up to renaming:", agree)

    # 3. Condensed pairwise distance vector: length n * (n - 1) / 2
    var d = pdist(points)
    print("pdist length:", d.size(), "(expected", n * (n - 1) // 2, ")")

    # 4. KDTree: 2-nearest neighbors and fixed-radius ball queries
    var tree = KDTree[dtype](points)
    var truth = Static[dtype, 3, 2]([0.0, 0.0, 6.0, 0.0, 3.0, 5.0])
    var nearest = tree.query[count=2](truth)
    var dist = nearest.distances.to_host()
    var idx = nearest.indices.to_host()
    for c in range(3):
        print("center", c, "nearest indices:", idx[2 * c], idx[2 * c + 1], "at dist", dist[2 * c], dist[2 * c + 1])

    var ball = tree.query_ball_point(truth, 1.0)
    var offsets = ball.offsets.to_host()
    for c in range(3):
        print("center", c, "points within radius 1.0:", offsets[c + 1] - offsets[c], "(expected", per_blob, ")")
```
