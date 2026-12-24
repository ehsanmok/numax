"""`numax.spatial`: pairwise distances, nearest-neighbor search, computational
geometry, and 3D rotations (`scipy.spatial`).

```mojo
from numax.spatial import (
    cdist, pdist, squareform, KDTree,
    ConvexHull, Delaunay, Voronoi, Rotation, Slerp,
)
```

| Module | Contents |
|---|---|
| `distance` | `cdist`, `pdist`, `squareform` -- euclidean, squared euclidean, cityblock, chebyshev, minkowski, cosine and correlation |
| `kdtree` | `KDTree` with `query`, `query_ball_point`, `query_pairs`, `count_neighbors` and Minkowski `p`-norm support |
| `geometry` | `ConvexHull` (2D/3D), `Delaunay` (2D/3D Bowyer-Watson with `find_simplex`), and `Voronoi` (2D dual) |
| `transform` | `Rotation` (quaternion/matrix/Euler/rotvec, CPU+GPU batch `.apply`) and `Slerp` |

Tier 2 over tensors.
"""

from .distance import cdist, pdist, squareform
from .geometry import ConvexHull, Delaunay, Voronoi
from .kdtree import BallPoints, KDQuery, KDTree
from .transform import Rotation, Slerp
