import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import numpy as np
import os
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from tqdm import tqdm
import argparse
from pathlib import Path
import json
import matplotlib.tri as mtri
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
from matplotlib.path import Path as MplPath
try:
    from Data.geometry import alpha_shape_triangulation
except ModuleNotFoundError:  # direct execution as `python Data/dataset_creation.py`
    from geometry import alpha_shape_triangulation
ROOT = Path(__file__).resolve().parent.parent
with open(f"{ROOT}/config/config.json", "r") as file:
    config = json.load(file)


def point_spacing_triangulation(xs, ys, alpha=3):
    """Build the locally filtered triangulation used by the grid interpolator."""
    source_pts = np.column_stack([xs, ys])
    _, keep = np.unique(source_pts, axis=0, return_index=True)
    # np.unique sorts points lexicographically. Build the triangulation from
    # that same deduplicated order so its triangle indices address `pts` and
    # the nearest-neighbour spacing array consistently.
    keep = np.sort(keep)
    pts = source_pts[keep]

    if len(pts) < 3:
        raise ValueError("At least three distinct points are required for triangulation")

    tri = alpha_shape_triangulation(pts, alpha=alpha)
    return pts, keep, tri


def triangulation_boundary(xs, ys, alpha=3):
    """Return straight segments around the accepted triangles' outer boundary."""
    pts, _, tri = point_spacing_triangulation(xs, ys, alpha=alpha)
    active = tri.triangles if tri.mask is None else tri.triangles[~tri.mask]
    edges = np.concatenate((active[:, [0, 1]], active[:, [1, 2]], active[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    return pts[boundary_edges]


def _boundary_loops(tri):
    """Trace outer and inner boundaries of accepted triangles as closed loops."""
    active = tri.triangles if tri.mask is None else tri.triangles[~tri.mask]
    if not len(active):
        return []
    edges = np.concatenate((active[:, [0, 1]], active[:, [1, 2]], active[:, [2, 0]]))
    edges.sort(axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    adjacency = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    unused = {tuple(edge) for edge in boundary_edges.tolist()}
    loops = []
    while unused:
        start, current = min(unused)
        unused.remove((start, current))
        loop, previous = [start, current], start
        while current != start:
            candidates = [v for v in adjacency[current] if v != previous
                          and tuple(sorted((current, v))) in unused]
            if not candidates:
                break
            nxt = candidates[0]
            unused.remove(tuple(sorted((current, nxt))))
            previous, current = current, nxt
            if current != start:
                loop.append(current)
        if current == start and len(loop) >= 4:
            loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _simplify_open(points, tolerance):
    if len(points) <= 2:
        return points
    direction = points[-1] - points[0]
    length2 = float(direction @ direction)
    if length2 == 0:
        distances = np.linalg.norm(points[1:-1] - points[0], axis=1)
    else:
        t = np.clip(((points[1:-1] - points[0]) @ direction) / length2, 0.0, 1.0)
        distances = np.linalg.norm(points[1:-1] - (points[0] + t[:, None] * direction), axis=1)
    if len(distances) == 0 or distances.max() <= tolerance:
        return points[[0, -1]]
    split = int(np.argmax(distances)) + 1
    return np.vstack((_simplify_open(points[:split + 1], tolerance)[:-1],
                      _simplify_open(points[split:], tolerance)))


def _simplify_closed(points, tolerance):
    ring = points[:-1] if np.allclose(points[0], points[-1]) else points
    if len(ring) < 4:
        return np.vstack((ring, ring[:1]))
    split = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    first = _simplify_open(ring[:split + 1], tolerance)
    second = _simplify_open(np.vstack((ring[split:], ring[:1])), tolerance)
    result = np.vstack((first[:-1], second))
    return result if np.allclose(result[0], result[-1]) else np.vstack((result, result[:1]))


def rasterize_simplified_boundary(tri, X, Y, tolerance):
    """Simplify small boundary zigzags and rasterize all loops, including holes."""
    loops = _boundary_loops(tri)
    if not loops:
        return None
    grid_points = np.column_stack((X.ravel(), Y.ravel()))
    spacing = max(abs(X[0, 1] - X[0, 0]), abs(Y[1, 0] - Y[0, 0]))
    mask = np.zeros(X.shape, dtype=bool)
    for ids in loops:
        points = np.column_stack((tri.x[ids], tri.y[ids]))
        points = _simplify_closed(points, tolerance)
        if len(points) < 4:
            continue
        inside = MplPath(points, closed=True).contains_points(
            grid_points, radius=0.05 * spacing
        ).reshape(X.shape)
        mask ^= inside
    return mask


def interp_on_grid(xs, ys, fields, X, Y, alpha=3, boundary_simplify_pixels=2.0):
    """Interpolate fields and return a gently simplified, general geometry mask."""
    pts, keep, tri = point_spacing_triangulation(xs, ys, alpha=alpha)
    values = [field[keep] for field in fields]
    outputs = [mtri.LinearTriInterpolator(tri, field)(X, Y).filled(np.nan)
               for field in values]
    spacing = max(abs(X[0, 1] - X[0, 0]), abs(Y[1, 0] - Y[0, 0]))
    geometry_mask = rasterize_simplified_boundary(
        tri, X, Y, tolerance=boundary_simplify_pixels * spacing
    )
    support = mtri.LinearTriInterpolator(tri, np.ones(len(pts)))(X, Y)
    support_mask = np.isfinite(np.ma.filled(support, np.nan))
    geometry_mask = support_mask if geometry_mask is None else geometry_mask & support_mask
    return outputs, geometry_mask

def create():

    parser = argparse.ArgumentParser(description="Dataset creation for multiple CFD comsol simulations")
    parser.add_argument("-f",   "--folder")
    parser.add_argument("-m",   "--meta")
    parser.add_argument("-j",   "--json_file")
    parser.add_argument("-t",   "--threshold",     default = 0.01, type = float)
    parser.add_argument("-n",   "--grid_per_axis", default = 256,  type = int)
    parser.add_argument("-l_c", "--length_cap",    default = None, type = float)
    parser.add_argument("-s_p", "--shift_up",      default = 0.0,  type = float)
    parser.add_argument(
        "--boundary_simplify_pixels", default=2.0, type=float,
        help="boundary simplification tolerance in grid pixels (default: 2.0)",
    )
    parser.add_argument(
        "--alpha", default=3.0, type=float,
        help="local-spacing cutoff for rejecting triangles (increase for highly elongated meshes)",
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="skip non-empty output CSVs already present in the *_domain folder",
    )

    args = parser.parse_args()

    with open(args.json_file, "r") as f:
        re_mapping = json.load(f)

    input_dir = ROOT / args.folder
    output_dir = ROOT / f"{args.folder}_domain"
    files = os.listdir(input_dir)
    processed_count = 0
    for file in tqdm(files):
        file = Path(file)
        if file.suffix.lower() == '.csv':

            output_csv = output_dir / file.name
            if args.skip_existing and output_csv.is_file() and output_csv.stat().st_size > 100:
                with output_csv.open("rb") as output_file:
                    complete_output = sum(1 for _ in output_file) == args.grid_per_axis ** 2 + 1
                if complete_output:
                    continue

            re = float(re_mapping[file.stem])

            df = pd.read_csv(input_dir / file)

            if args.length_cap:
                df = df[df["x"] <= args.length_cap]

            x = df["x"].values
            y = df["y"].values
            u = df["u (m/s)"].values
            v = df["v (m/s)"].values
            p = df["p (Pa)"].values
            boundary_type = (
                df["boundary_type"].to_numpy(dtype=np.int16)
                if "boundary_type" in df.columns
                else np.zeros(len(df), dtype=np.int16)
            )
            source_mask = (
                pd.to_numeric(df["mask"], errors="coerce").fillna(0).to_numpy() > 0.5
                if "mask" in df.columns
                else np.ones(len(df), dtype=bool)
            )

            valid = (
                np.isfinite(x) &
                np.isfinite(y) &
                np.isfinite(u) &
                np.isfinite(v) &
                np.isfinite(p) &
                source_mask &
                np.isfinite(boundary_type)
            )


            x = x[valid]
            y = y[valid]
            u = u[valid]
            v = v[valid]
            p = p[valid]
            boundary_type = boundary_type[valid]

            # Scale factor so that x spans [0, 1]
            x_range = x.max() - x.min()
            y_range = y.max() - y.min()

            fits = (x.min() >= 0 and x.max() <= 1 and
                    y.min() >= 0 and y.max() <= 1)

            if fits:
                # Already inside the canvas: keep the original size
                x_scaled = x.copy()
                y_scaled = y.copy()
            else:
                # Outside [0, 1]: scale by the longer side, preserving aspect ratio
                scale = max(x_range, y_range)
                x_scaled = (x - x.min()) / scale
                y_scaled = (y - y.min()) / scale

            xi = np.linspace(0, 1, args.grid_per_axis)
            yi = np.linspace(0, 1, args.grid_per_axis)

            X, Y = np.meshgrid(xi, yi)

            y_scaled = y_scaled + args.shift_up
            (U, V, P), geometry_mask = interp_on_grid(
                x_scaled, y_scaled, [u, v, p], X, Y, alpha=args.alpha,
                boundary_simplify_pixels=args.boundary_simplify_pixels,
            )

            # Valid CFD region
            mask = (
                ~np.isnan(U) &
                ~np.isnan(V) &
                ~np.isnan(P)
            )
            if geometry_mask is not None:
                mask &= geometry_mask

            # The same point-spacing-filtered geometry rule applies to every
            # problem; labels are transferred to the resulting mask boundary.
            labeled = boundary_type > 0

            # Transfer the manually assigned source edge classes to the
            # rasterized mask boundary. Labels are nearest-neighbor values,
            # so the integer class IDs are preserved.
            boundary_grid = np.zeros(mask.shape, dtype=np.int16)
            if labeled.any():
                source_xy = np.column_stack([x_scaled[labeled], y_scaled[labeled]])
                target_edge = mask & ~binary_erosion(mask)
                if target_edge.any():
                    tree = cKDTree(source_xy)
                    target_xy = np.column_stack([X[target_edge], Y[target_edge]])
                    _, nearest = tree.query(target_xy)
                    boundary_grid[target_edge] = boundary_type[labeled][nearest]

            # Keep NaN outside the valid region
            U = np.where(mask, U, np.nan)
            V = np.where(mask, V, np.nan)
            P = np.where(mask, P, np.nan)

            # Clip only valid values
            U[mask & (U < config["Stats"][args.meta]["U_CLIP_MIN"])] = config["Stats"][args.meta]["U_CLIP_MIN"]
            U[mask & (U > config["Stats"][args.meta]["U_CLIP_MAX"])] = config["Stats"][args.meta]["U_CLIP_MAX"]

            V[mask & (V < config["Stats"][args.meta]["V_CLIP_MIN"])] = config["Stats"][args.meta]["V_CLIP_MIN"]
            V[mask & (V > config["Stats"][args.meta]["V_CLIP_MAX"])] = config["Stats"][args.meta]["V_CLIP_MAX"]

            P[mask & (P < config["Stats"][args.meta]["P_CLIP_MIN"])] = config["Stats"][args.meta]["P_CLIP_MIN"]
            P[mask & (P > config["Stats"][args.meta]["P_CLIP_MAX"])] = config["Stats"][args.meta]["P_CLIP_MAX"]

            new_df = pd.DataFrame({
                "x": X.flatten(),
                "y": Y.flatten(),
                "u (m/s)": U.flatten(),
                "v (m/s)": V.flatten(),
                "p (Pa)": P.flatten(),
                "Re": np.full(X.size, re),
                "mask": mask.flatten(),
                "boundary_type": boundary_grid.flatten()
            })
            output_dir.mkdir(parents=True, exist_ok=True)
            temp_csv = output_csv.with_suffix(output_csv.suffix + ".tmp")
            new_df.to_csv(temp_csv)
            temp_csv.replace(output_csv)
            processed_count += 1

    if processed_count == 0:
        print(f"No new CSVs processed for {args.meta}; existing outputs were kept.")
        return

    fig, axes = plt.subplots(1, 5, figsize=(12, 5))
    a = axes[0].contourf(X, Y, U, levels=50, cmap="jet")
    plt.colorbar(a)
    moving_wall = boundary_grid == 4
    if moving_wall.any():
        rows, cols = np.where(moving_wall)
        stride = max(1, len(rows) // 12)
        axes[0].quiver(
            X[rows[::stride], cols[::stride]], Y[rows[::stride], cols[::stride]],
            np.full(len(rows[::stride]), -0.5), np.zeros(len(rows[::stride])),
            color="white", angles="xy", scale_units="xy", scale=5, width=0.006,
        )
        axes[0].set_title("u velocity; arrows show moving lid (-0.5 m/s)")
    else:
        axes[0].set_title("u velocity")
    axes[0].set_aspect("equal")

    a = axes[1].contourf(X, Y, V, levels=50, cmap="jet")
    axes[1].set_title("v velocity")
    plt.colorbar(a)
    axes[1].set_aspect("equal")

    a = axes[2].contourf(X, Y, np.hypot(U, V), levels=50, cmap="jet")
    axes[2].set_title("mag")
    plt.colorbar(a)
    axes[2].set_aspect("equal")

    a = axes[3].contourf(X, Y, P, levels=50, cmap="jet")
    axes[3].set_title("Pressure (Pa)")
    plt.colorbar(a)
    axes[3].set_aspect("equal")

    a = axes[4].contourf(X, Y, mask, levels=50, cmap="jet")
    axes[4].set_title("Mask")
    plt.colorbar(a)
    axes[4].set_aspect("equal")

    plt.suptitle(f"Re (unnormalised): {re}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    create()
