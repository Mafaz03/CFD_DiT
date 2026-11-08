"""Manually label mask-boundary cells in a folder of CFD CSV files.

Run from the repository root with:
    python Data/label_boundaries.py --folder Data/Problems/Re_1_1

Drag a rectangle around boundary cells after choosing a class (1-4). Press Save
to add ``boundary_type`` to every CSV in the folder. Interior cells are 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


BOUNDARY_CLASSES = {
    1: "Normal no slip",
    2: "Inlet",
    3: "Outlet",
    4: "Moving wall",
}
COLORS = {0: "#d9d9d9", 1: "#377eb8", 2: "#4daf4a", 3: "#e41a1c", 4: "#984ea3"}


def valid_domain_mask(df: pd.DataFrame, path: Path) -> np.ndarray:
    required = {"x", "y", "u (m/s)", "v (m/s)", "p (Pa)"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    valid = np.ones(len(df), dtype=bool)
    for column in ("x", "y", "u (m/s)", "v (m/s)", "p (Pa)"):
        valid &= np.isfinite(df[column].to_numpy(dtype=float))
    if "mask" in df.columns:
        valid &= pd.to_numeric(df["mask"], errors="coerce").fillna(0).to_numpy() > 0.5
    return valid


def read_geometry(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    valid = valid_domain_mask(df, path)

    side = int(round(np.sqrt(len(df))))
    if side * side != len(df):
        raise ValueError(f"{path} has {len(df)} rows; expected a square grid")
    valid_grid = valid.reshape(side, side)
    edge = valid_grid & ~binary_erosion(valid_grid)
    return df, x, y, edge.ravel()


def write_labels(
    files: list[Path],
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    reference_edge: np.ndarray,
    reference_labels: np.ndarray,
) -> None:
    """Transfer classes by coordinates to each CSV's own mask boundary."""
    source_edge = reference_edge & (reference_labels > 0)
    source_xy = np.column_stack((reference_x[source_edge], reference_y[source_edge]))
    source_labels = reference_labels[source_edge]
    if not len(source_xy):
        raise ValueError("No labeled reference edge points to transfer")
    tree = cKDTree(source_xy)
    for path in files:
        out = pd.read_csv(path)
        valid = valid_domain_mask(out, path)
        side = int(round(np.sqrt(len(out))))
        if side * side != len(out):
            raise ValueError(f"{path} has {len(out)} rows; expected a square grid")
        valid_grid = valid.reshape(side, side)
        edge_grid = valid_grid & ~binary_erosion(valid_grid)
        edge = edge_grid.ravel()
        target_xy = np.column_stack((out["x"].to_numpy(dtype=float)[edge], out["y"].to_numpy(dtype=float)[edge]))
        labels = np.zeros(len(out), dtype=np.uint8)
        if len(target_xy):
            labels[np.flatnonzero(edge)] = source_labels[tree.query(target_xy)[1]]
        out["boundary_type"] = labels
        out.to_csv(path, index=False)


def write_all_normal(files: list[Path]) -> None:
    """Label each CSV's complete boundary, including obstacle walls, as class 1."""
    for path in files:
        out = pd.read_csv(path)
        valid = valid_domain_mask(out, path)
        side = int(round(np.sqrt(len(out))))
        if side * side != len(out):
            raise ValueError(f"{path} has {len(out)} rows; expected a square grid")
        valid_grid = valid.reshape(side, side)
        edge = valid_grid & ~binary_erosion(valid_grid)
        labels = np.zeros(len(out), dtype=np.uint8)
        labels[edge.ravel()] = 1
        out["boundary_type"] = labels
        out.to_csv(path, index=False)


def simplify_open_line(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Simplify raster contour steps into straight display segments."""
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    direction = end - start
    length2 = float(direction @ direction)
    if length2 == 0:
        distances = np.linalg.norm(points[1:-1] - start, axis=1)
    else:
        t = np.clip(((points[1:-1] - start) @ direction) / length2, 0.0, 1.0)
        distances = np.linalg.norm(points[1:-1] - (start + t[:, None] * direction), axis=1)
    if len(distances) == 0 or distances.max() <= tolerance:
        return points[[0, -1]]
    split = int(np.argmax(distances)) + 1
    return np.vstack((
        simplify_open_line(points[: split + 1], tolerance)[:-1],
        simplify_open_line(points[split:], tolerance),
    ))


def simplify_contour(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Simplify a closed contour loop without opening it."""
    if len(points) < 5 or not np.allclose(points[0], points[-1]):
        return simplify_open_line(points, tolerance)
    ring = points[:-1]
    split = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    first = simplify_open_line(ring[: split + 1], tolerance)
    second = simplify_open_line(np.vstack((ring[split:], ring[:1])), tolerance)
    result = np.vstack((first, second[1:]))
    if not np.allclose(result[0], result[-1]):
        result = np.vstack((result, result[0]))
    return result


def outer_envelope(x_grid: np.ndarray, y_grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Build a continuous outer boundary from each grid column's valid extent."""
    xs = x_grid[0, :]
    ys = y_grid[:, 0]
    bottom = np.full(xs.shape, np.nan, dtype=float)
    top = np.full(xs.shape, np.nan, dtype=float)
    for col in range(mask.shape[1]):
        rows = np.flatnonzero(mask[:, col])
        if rows.size:
            bottom[col] = ys[rows[0]]
            top[col] = ys[rows[-1]]

    valid_cols = np.isfinite(bottom) & np.isfinite(top)
    if valid_cols.sum() < 2:
        raise ValueError("Could not find enough valid columns to draw the outer boundary")
    bottom = np.interp(xs, xs[valid_cols], bottom[valid_cols])
    top = np.interp(xs, xs[valid_cols], top[valid_cols])
    upper = np.column_stack((xs, top))
    lower = np.column_stack((xs[::-1], bottom[::-1]))
    return np.vstack((upper, lower, upper[:1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="Data/Problems/Re_1_1", help="Folder containing the UUID CSV files")
    parser.add_argument(
        "--assign-all-normal",
        action="store_true",
        help="Set every valid-mask boundary cell to class 1 in all CSVs, then exit",
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found in {folder}")

    reference = files[0]
    df, x, y, edge = read_geometry(reference)
    edge_indices = np.flatnonzero(edge)
    if edge_indices.size == 0:
        raise SystemExit(f"No valid-mask boundary found in {reference}")

    # Require the same grid coordinates, but allow each case's mask to have
    # its own raster boundary. Labels are transferred by nearest edge point.
    for path in files[1:]:
        other, ox, oy, oedge = read_geometry(path)
        if len(other) != len(df):
            raise SystemExit(f"{path} does not have the same grid size as {reference}; cannot transfer labels safely")
        if not (np.allclose(ox, x, equal_nan=True) and np.allclose(oy, y, equal_nan=True)):
            raise SystemExit(f"{path} has different coordinates from {reference}; cannot transfer labels safely")

    if args.assign_all_normal:
        write_all_normal(files)
        print(f"Set all {int(edge.sum())} boundary cells to class 1 in {len(files)} CSV files under {folder}.")
        return

    labels = np.zeros(len(df), dtype=np.uint8)
    if "boundary_type" in df.columns:
        prior_labels = df["boundary_type"].fillna(0).to_numpy(dtype=np.int64)
        if not np.isin(prior_labels, [0, 1, 2, 3, 4]).all():
            raise SystemExit(f"{reference} has boundary_type values outside 0-4")
        labels = prior_labels.astype(np.uint8)
        labels[~edge] = 0
    points = np.column_stack((x[edge], y[edge]))
    side = int(round(np.sqrt(len(df))))
    valid = np.ones(len(df), dtype=bool)
    for column in ("x", "y", "u (m/s)", "v (m/s)", "p (Pa)"):
        valid &= np.isfinite(df[column].to_numpy(dtype=float))
    if "mask" in df.columns:
        valid &= pd.to_numeric(df["mask"], errors="coerce").fillna(0).to_numpy() > 0.5
    valid_grid = valid.reshape(side, side)
    current_class = 1

    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_axes([0.035, 0.18, 0.77, 0.74])
    ax_classes = fig.add_axes([0.83, 0.56, 0.15, 0.30])
    ax_undo = fig.add_axes([0.83, 0.42, 0.15, 0.07])
    ax_save = fig.add_axes([0.83, 0.31, 0.15, 0.07])
    ax_help = fig.add_axes([0.83, 0.10, 0.15, 0.18])
    ax_help.axis("off")
    ax_help.text(0, 1, "Drag a rectangle across edge cells to assign the selected class.\n\nKeys 1–4 also select a class.\nInterior cells stay 0.", va="top", fontsize=10)

    # Draw every contour of the actual finite-data mask, including internal
    # steps and disconnected sections. The selection itself still targets the
    # exact boundary cells from binary erosion above.
    x_grid = x.reshape(side, side)
    y_grid = y.reshape(side, side)
    x_axis = np.unique(x_grid[0, :])
    y_axis = np.unique(y_grid[:, 0])
    dx = float(np.nanmedian(np.abs(np.diff(x_axis))))
    dy = float(np.nanmedian(np.abs(np.diff(y_axis))))
    # Pad with exterior cells so contours also close where a boundary touches
    # the edge of the canvas. Contour extraction retains every step and hole.
    x_padded = np.r_[x_axis[0] - dx, x_axis, x_axis[-1] + dx]
    y_padded = np.r_[y_axis[0] - dy, y_axis, y_axis[-1] + dy]
    mask_padded = np.pad(valid_grid.astype(np.float32), 1, constant_values=0)
    contour_set = ax.contour(x_padded, y_padded, mask_padded, levels=[0.5])
    contour_paths = contour_set.allsegs[0]
    contour_set.remove()
    line_tolerance = 0.75 * max(dx, dy)
    display_segments = []
    for contour in contour_paths:
        outline = simplify_contour(contour, line_tolerance)
        if len(outline) >= 2:
            display_segments.append(np.stack((outline[:-1], outline[1:]), axis=1))
    if not display_segments:
        raise SystemExit(f"Could not draw a mask contour for {reference}")
    display_segments = np.concatenate(display_segments, axis=0)
    display_midpoints = display_segments.mean(axis=1)
    nearest_edge = cKDTree(points).query(display_midpoints)[1]
    line_collection = LineCollection(
        display_segments,
        colors=[COLORS[int(labels[edge_indices[i]])] for i in nearest_edge],
        linewidths=3.0,
        capstyle="round",
        zorder=3,
    )
    ax.add_collection(line_collection)
    # A 3x y display scale keeps this shallow channel selectable without the
    # severe stretch from auto aspect or the tiny strip from strict equal aspect.
    ax.set_aspect(3.0, adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Boundary labels — {reference.name}")
    ax.grid(alpha=0.2)
    # Fit the physical aspect ratio to the actual fluid region, not the padded
    # 0–1 canvas. Extra x margin keeps points at x=0 inside the drag region.
    plot_x, plot_y = x[valid], y[valid]
    xspan = np.nanmax(plot_x) - np.nanmin(plot_x)
    yspan = np.nanmax(plot_y) - np.nanmin(plot_y)
    ax.set_xlim(np.nanmin(plot_x) - 0.05 * xspan, np.nanmax(plot_x) + 0.02 * xspan)
    ax.set_ylim(np.nanmin(plot_y) - 0.06 * yspan, np.nanmax(plot_y) + 0.06 * yspan)

    radio = RadioButtons(ax_classes, [f"{k}: {v}" for k, v in BOUNDARY_CLASSES.items()], active=0)
    counts_text = fig.text(0.06, 0.085, "", fontsize=10)
    status_text = fig.text(0.06, 0.045, "Ready. Drag a rectangle across an edge section.", fontsize=10, color="#333333")
    undo_button = Button(ax_undo, "Undo last selection")
    save_button = Button(ax_save, "Save labels to all CSVs")
    history: list[tuple[np.ndarray, np.ndarray]] = []
    drag_start = None
    drag_patch = None

    def refresh() -> None:
        edge_labels = labels[edge]
        line_collection.set_color([COLORS[int(labels[edge_indices[i]])] for i in nearest_edge])
        counts = [f"{k}: {int(np.sum(edge_labels == k))}" for k in BOUNDARY_CLASSES]
        counts_text.set_text("Boundary cells labeled: " + "   ".join(counts))
        fig.canvas.draw_idle()

    def on_class(label: str) -> None:
        nonlocal current_class
        current_class = int(label[0])

    def apply_rectangle(x0: float, y0: float, x1: float, y1: float) -> None:
        xlo, xhi = sorted((x0, x1))
        ylo, yhi = sorted((y0, y1))
        selected = (
            (points[:, 0] >= xlo) & (points[:, 0] <= xhi)
            & (points[:, 1] >= ylo) & (points[:, 1] <= yhi)
        )
        if not np.any(selected):
            status_text.set_text("No edge cells inside that rectangle. Try a slightly larger one.")
            fig.canvas.draw_idle()
            return
        prior = labels[edge_indices[selected]].copy()
        history.append((edge_indices[selected], prior))
        labels[edge_indices[selected]] = current_class
        status_text.set_color("#333333")
        status_text.set_text(f"Selected {int(selected.sum())} edge cells as {current_class}: {BOUNDARY_CLASSES[current_class]}.")
        refresh()

    def on_press(event) -> None:
        nonlocal drag_start, drag_patch
        if event.inaxes is not ax or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        drag_start = (event.xdata, event.ydata)
        drag_patch = Rectangle(
            drag_start, 0, 0, fill=False, edgecolor="#f28e2b", linewidth=1.8, zorder=10
        )
        ax.add_patch(drag_patch)

    def on_motion(event) -> None:
        if drag_start is None or drag_patch is None or event.inaxes is not ax:
            return
        x0, y0 = drag_start
        x1, y1 = event.xdata, event.ydata
        drag_patch.set_xy((min(x0, x1), min(y0, y1)))
        drag_patch.set_width(abs(x1 - x0))
        drag_patch.set_height(abs(y1 - y0))
        fig.canvas.draw_idle()

    def on_release(event) -> None:
        nonlocal drag_start, drag_patch
        if drag_start is None:
            return
        if event.xdata is not None and event.ydata is not None:
            apply_rectangle(drag_start[0], drag_start[1], event.xdata, event.ydata)
        if drag_patch is not None:
            drag_patch.remove()
        drag_start = None
        drag_patch = None
        fig.canvas.draw_idle()

    def undo(_event) -> None:
        if history:
            indices, prior = history.pop()
            labels[indices] = prior
            status_text.set_text(f"Undid the last selection ({len(indices)} edge cells).")
            refresh()

    def save(_event) -> None:
        if np.any(labels[edge] == 0):
            remaining = int(np.sum(labels[edge] == 0))
            status_text.set_color("#b22222")
            status_text.set_text(f"Not saved: classify the remaining {remaining} edge cells first. Counts are shown above.")
            fig.canvas.draw_idle()
            return
        try:
            write_labels(files, x, y, edge, labels)
        except Exception as exc:
            status_text.set_color("#b22222")
            status_text.set_text(f"Save failed: {type(exc).__name__}: {exc}")
            fig.canvas.draw_idle()
            return
        status_text.set_color("#167a36")
        status_text.set_text(f"Saved boundary_type to {len(files)} CSV files in {folder}.")
        ax.set_title(f"Saved boundary_type to {len(files)} CSV files")
        fig.canvas.draw_idle()

    def on_key(event) -> None:
        if event.key in {"1", "2", "3", "4"}:
            radio.set_active(int(event.key) - 1)

    radio.on_clicked(on_class)
    undo_button.on_clicked(undo)
    save_button.on_clicked(save)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    refresh()
    plt.show()


if __name__ == "__main__":
    main()
