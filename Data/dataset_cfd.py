import torch
from torch.utils.data import Dataset, DataLoader
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import shift

import numpy as np

from scipy.interpolate import griddata

import json

ROOT = Path(__file__).resolve().parent.parent

with open(f"{ROOT}/config/config.json", "r") as file:
    config = json.load(file)

import numpy as np
from scipy.ndimage import binary_erosion


def to_unit_range(x, lo, hi, **kwargs):   return 2.0 * (x - lo) / (hi - lo) - 1.0
def from_unit_range(y, lo, hi, **kwargs): return (y + 1.0) / 2.0 * (hi - lo) + lo

def normalise_case(u, v, p, re, rho=1000.0, mask=None):
    """Per-case nondimensionalisation from the raw mesh nodes only."""
    valid = np.ones(np.shape(u), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    valid &= np.isfinite(u) & np.isfinite(v) & np.isfinite(p)
    if not valid.any():
        raise ValueError("Cannot nondimensionalise a case with no valid fluid cells")
    U_ref = np.percentile(np.hypot(u[valid], v[valid]), 99.9)  # robust peak speed
    p_ref = np.median(p[valid])                                # arbitrary pressure datum

    u_nd = u / U_ref                              # divide only; never subtract a mean
    v_nd = v / U_ref
    # blended scale: viscous at low Re, inertial at high Re
    p_nd = (p - p_ref) / (rho * U_ref**2) * (re / (1.0 + re))
    if not np.isfinite(U_ref) or U_ref <= 0:
        raise ValueError("Cannot nondimensionalise a case with zero or invalid velocity scale")
    return u_nd, v_nd, p_nd


def get_boundary_coordinates(mask, u_grid, v_grid, U, V, tol=1e-1):
    """
    Returns boundary-condition masks with the same shape as the input grid.

    wall_mask:
        1 where boundary AND u = 0, v = 0
        0 elsewhere

    uv_mask:
        1 where boundary AND u = U, v = V
        0 elsewhere
    """

    # Find cells directly on the edge of the mask
    eroded = binary_erosion(mask.astype(bool))
    boundary = mask.astype(bool) & ~eroded

    # u = 0, v = 0
    wall = (
        np.isclose(u_grid, 0.0, atol=tol) &
        np.isclose(v_grid, 0.0, atol=tol)
    )

    # u = U, v = V
    uv = (
        np.isclose(u_grid, U, atol=tol) &
        np.isclose(v_grid, V, atol=tol)
    )

    # Only accept velocity conditions on the boundary
    wall_mask = (boundary & wall).astype(np.float32)
    uv_mask = (boundary & uv).astype(np.float32)

    return wall_mask, uv_mask


def randomize_orientation(uvp_grid, mask, wall_xy, uv_xy, boundary_type,
                          x_grid, y_grid, cfg, mode):
    """Apply one random orientation choice while preserving vector directions.

    Lid-driven cases choose +90, -90, or unchanged. Other cases choose
    +90, -90, a horizontal flip, or unchanged. Each option has equal
    probability, and transforms are never combined.
    """
    if mode == "lid_driven":
        transform = np.random.choice(("rotate_ccw", "rotate_cw", "none"))
    elif mode == "rotate_flip":
        transform = np.random.choice(("rotate_ccw", "rotate_cw", "horizontal_mirror", "none"))
    else:
        raise ValueError(f"Unknown orientation augmentation mode: {mode}")

    if transform == "none":
        return uvp_grid, mask, wall_xy, uv_xy, boundary_type, x_grid, y_grid

    inside = mask > 0.5
    u = np.where(inside, from_unit_range(uvp_grid[0], cfg["U_CLIP_MIN"], cfg["U_CLIP_MAX"]), 0.0)
    v = np.where(inside, from_unit_range(uvp_grid[1], cfg["V_CLIP_MIN"], cfg["V_CLIP_MAX"]), 0.0)
    p = uvp_grid[2]

    if transform in {"rotate_ccw", "rotate_cw"}:
        # Rows increase with y: k=3 is physical CCW; k=1 is physical CW.
        old_u, old_v = u, v
        if transform == "rotate_cw":
            rotation_k = 1
            u, v = np.rot90(old_v, 1), -np.rot90(old_u, 1)
            x_grid, y_grid = np.rot90(y_grid, 1), 1.0 - np.rot90(x_grid, 1)
        else:
            rotation_k = 3
            u, v = -np.rot90(old_v, 3), np.rot90(old_u, 3)
            x_grid, y_grid = 1.0 - np.rot90(y_grid, 3), np.rot90(x_grid, 3)
        p = np.rot90(p, rotation_k)
        mask = np.rot90(mask, rotation_k)
        wall_xy = np.rot90(wall_xy, rotation_k)
        uv_xy = np.rot90(uv_xy, rotation_k)
        boundary_type = np.rot90(boundary_type, rotation_k)
    elif transform == "vertical_flip":
        u, v = np.flip(u, axis=0), -np.flip(v, axis=0)
        p = np.flip(p, axis=0)
        mask = np.flip(mask, axis=0)
        wall_xy = np.flip(wall_xy, axis=0)
        uv_xy = np.flip(uv_xy, axis=0)
        boundary_type = np.flip(boundary_type, axis=0)
        x_grid, y_grid = np.flip(x_grid, axis=0), 1.0 - np.flip(y_grid, axis=0)
    elif transform == "horizontal_mirror":
        u, v = -np.flip(u, axis=1), np.flip(v, axis=1)
        p = np.flip(p, axis=1)
        mask = np.flip(mask, axis=1)
        wall_xy = np.flip(wall_xy, axis=1)
        uv_xy = np.flip(uv_xy, axis=1)
        boundary_type = np.flip(boundary_type, axis=1)
        x_grid, y_grid = 1.0 - np.flip(x_grid, axis=1), np.flip(y_grid, axis=1)

    mask = np.ascontiguousarray(mask)
    uvp_grid = np.stack([
        np.where(mask > 0.5, to_unit_range(u, cfg["U_CLIP_MIN"], cfg["U_CLIP_MAX"]), 0.0),
        np.where(mask > 0.5, to_unit_range(v, cfg["V_CLIP_MIN"], cfg["V_CLIP_MAX"]), 0.0),
        np.where(mask > 0.5, p, 0.0),
    ]).astype(np.float32)
    return tuple(np.ascontiguousarray(a) for a in
                 (uvp_grid, mask, wall_xy, uv_xy, boundary_type, x_grid, y_grid))

class dataset_csv(Dataset):

    def __init__(
        self,
        folder: str,
        meta: str,
        grid_size: int = 256,
        eps = 0.001,
        include_boundary_type: bool = False,
        include_boundary_coordinates: bool = False,
        orientation_augmentation: str | None = 'auto',
        random_shift: bool = True,
    ):
        self.folder = Path(folder)

        allowed_exts = {".csv"}

        self.all_pths = [
            self.folder / name
            for name in os.listdir(self.folder)
            if Path(name).suffix.lower() in allowed_exts
        ]

        self.grid_size = grid_size
        self.meta = meta
        self.eps = eps
        self.include_boundary_type = include_boundary_type
        self.include_boundary_coordinates = include_boundary_coordinates
        self.random_shift = random_shift
        if orientation_augmentation == "auto":
            self.orientation_augmentation = (
                "lid_driven"
                if meta.casefold() in {"lid_driven", "lid_driven_flow"}
                else "rotate_flip"
            )
        else:
            self.orientation_augmentation = orientation_augmentation

        with open(f"{ROOT}/Data/Problems/{meta}.json", "r") as file:
            self.re_json = json.load(file)

    def __len__(self):
        return len(self.all_pths)

    def __getitem__(self, index):
        selected = self.all_pths[index]
        df = pd.read_csv(selected)

        n = self.grid_size
        cfg = config["Stats"][self.meta]

        # Physical/grid coordinates are retained as a separate spatial condition.
        x_grid = df["x"].to_numpy(dtype=np.float32).reshape(n, n)
        y_grid = df["y"].to_numpy(dtype=np.float32).reshape(n, n)

        # CSVs are already on the 256x256 canvas, so read them directly
        u_grid = df["u (m/s)"].values.astype(np.float32).reshape(n, n)
        v_grid = df["v (m/s)"].values.astype(np.float32).reshape(n, n)
        P_grid = df["p (Pa)"].values.astype(np.float32).reshape(n, n)

        # mask = flagged valid AND all fields finite
        mask_values = pd.to_numeric(df["mask"], errors="coerce").to_numpy(dtype=np.float32)
        mask = (np.isfinite(mask_values) & (mask_values > 0.5)).reshape(n, n)
        mask &= ~np.isnan(u_grid) & ~np.isnan(v_grid) & ~np.isnan(P_grid)
        mask = mask.astype(np.float32)
        inside = mask > 0.5

        # Optional manually labeled edge classes: 0=not an edge, 1-4=class.
        boundary_type = (
            df["boundary_type"].to_numpy(dtype=np.int64).reshape(n, n)
            if "boundary_type" in df.columns
            else np.zeros((n, n), dtype=np.int64)
        )

        # Clip (NaN stays NaN)
        u_grid = np.clip(u_grid, cfg["U_CLIP_MIN"], cfg["U_CLIP_MAX"])
        v_grid = np.clip(v_grid, cfg["V_CLIP_MIN"], cfg["V_CLIP_MAX"])
        P_grid = np.clip(P_grid, cfg["P_CLIP_MIN"], cfg["P_CLIP_MAX"])

        # Boundary masks (isclose(NaN, 0) is False, so outside never counts as wall)
        wall_xy, uv_xy = get_boundary_coordinates(mask, u_grid, v_grid, U=1.0, V=0.0)
        if "boundary_type" in df.columns and np.any(boundary_type > 0):
            edge = inside & ~binary_erosion(inside)
            # Manual classes: 1=stationary no-slip wall, 2=inlet, 3=outlet,
            # 4=moving wall. Use the explicit labels instead of inferring
            # boundary identity from interpolated velocity values.
            wall_xy = (edge & (boundary_type == 1)).astype(np.float32)
            uv_xy = (edge & (boundary_type == 2)).astype(np.float32)
        else:
            # Older datasets have no manual class column. Preserve their
            # existing wall/inlet boundary masks in the new class condition.
            boundary_type = np.zeros((n, n), dtype=np.int64)
            boundary_type[wall_xy > 0.5] = 1
            boundary_type[uv_xy > 0.5] = 2

        # Normalize, then fill outside with a neutral value
        u_grid = to_unit_range(u_grid, cfg["U_CLIP_MIN"], cfg["U_CLIP_MAX"])
        v_grid = to_unit_range(v_grid, cfg["V_CLIP_MIN"], cfg["V_CLIP_MAX"])
        P_grid = to_unit_range(P_grid, cfg["P_CLIP_MIN"], cfg["P_CLIP_MAX"])

        u_grid = np.where(inside, u_grid, 0.0)
        v_grid = np.where(inside, v_grid, 0.0)
        P_grid = np.where(inside, P_grid, 0.0)

        uvp_grid = np.stack([u_grid, v_grid, P_grid], axis=0).astype(np.float32)

        # --------------------------------------------------
        # Random shift inside the empty margins
        # --------------------------------------------------
        ys, xs = np.where(mask > 0.5)

        if self.random_shift and len(ys) > 0:
            x_lo, x_hi = -xs.min(), n - 1 - xs.max()      # allowed dx range: left .. right
            y_lo, y_hi = -ys.min(), n - 1 - ys.max()      # allowed dy range: down .. up

            axes_with_room = []
            if x_hi - x_lo > 0:
                axes_with_room.append("x")
            if y_hi - y_lo > 0:
                axes_with_room.append("y")

            dx, dy = 0, 0
            if axes_with_room:
                axis = np.random.choice(axes_with_room)       # one axis only, never both
                if axis == "x":
                    dx = np.random.randint(x_lo, x_hi + 1)    # uniform over every x position
                else:
                    dy = np.random.randint(y_lo, y_hi + 1)    # uniform over every y position

            if dx != 0 or dy != 0:
                uvp_grid = np.roll(uvp_grid, shift=(dy, dx), axis=(1, 2))
                mask     = np.roll(mask,     shift=(dy, dx), axis=(0, 1))
                wall_xy  = np.roll(wall_xy,  shift=(dy, dx), axis=(0, 1))
                uv_xy    = np.roll(uv_xy,    shift=(dy, dx), axis=(0, 1))
                boundary_type = np.roll(boundary_type, shift=(dy, dx), axis=(0, 1))
                x_grid = np.roll(x_grid, shift=(dy, dx), axis=(0, 1))
                y_grid = np.roll(y_grid, shift=(dy, dx), axis=(0, 1))

        if self.orientation_augmentation:
            uvp_grid, mask, wall_xy, uv_xy, boundary_type, x_grid, y_grid = randomize_orientation(
                uvp_grid, mask, wall_xy, uv_xy, boundary_type, x_grid, y_grid,
                cfg, self.orientation_augmentation,
            )
        # import pdb; pdb.set_trace();
        number = self.re_json[selected.stem]

        sample = (
            uvp_grid,
            (number - cfg["Re_Mean"]) / cfg["Re_Std"],
            mask,
            wall_xy,
            uv_xy
        )
        if self.include_boundary_type:
            sample = (*sample, boundary_type.astype(np.int64))
        if self.include_boundary_coordinates:
            # Sparse coordinate map: normalized physical (x,y) at the current
            # one-pixel mask boundary, and -2 elsewhere as an explicit sentinel.
            shifted_inside = mask > 0.5
            edge = shifted_inside & ~binary_erosion(shifted_inside)
            coords = np.full((2, n, n), -2.0, dtype=np.float32)
            coords[0, edge] = to_unit_range(x_grid[edge], 0.0, 1.0)
            coords[1, edge] = to_unit_range(y_grid[edge], 0.0, 1.0)
            return (*sample, coords)
        return sample


def compute_residuals(u, v, P, Re, p_blend=False, dx=None, dy=None):
    """
    u, v, P: nondimensional fields (output of normalise_case, then from_unit_range).
    dx and dy are grid spacings in the same nondimensional length units as
    the fields. If omitted, the grid is assumed to span [0,1] in each axis.
    p_blend=False: P was scaled as (p - p_ref)/(rho U^2)            (use for Lid_Driven)
    p_blend=True : P was scaled with the extra Re/(1+Re) factor     (matches the blended normalise_case)
    """
    H, W = u.shape
    dx = 1.0 / (W - 1) if dx is None else float(dx)
    dy = 1.0 / (H - 1) if dy is None else float(dy)

    # First derivatives (np.gradient returns d/d(axis0)=y first, then d/d(axis1)=x)
    du_dy, du_dx = np.gradient(u, dy, dx)
    dv_dy, dv_dx = np.gradient(v, dy, dx)
    dp_dy, dp_dx = np.gradient(P, dy, dx)

    # Second derivatives
    lap_u = np.gradient(du_dx, dx, axis=1) + np.gradient(du_dy, dy, axis=0)
    lap_v = np.gradient(dv_dx, dx, axis=1) + np.gradient(dv_dy, dy, axis=0)

    divergence = du_dx + dv_dy

    k = (1.0 + Re) / Re if p_blend else 1.0        # undo the Re/(1+Re) pressure factor

    Rx = u * du_dx + v * du_dy + k * dp_dx - (1.0 / Re) * lap_u
    Ry = u * dv_dx + v * dv_dy + k * dp_dy - (1.0 / Re) * lap_v

    return divergence, Rx, Ry


if __name__ == "__main__":

    topic = "Inlet_Outlet"

    re_map = json.load(open(f"{ROOT}/Data/Problems/{topic}.json"))
    folder = Path(f"{ROOT}/Data/Problems/{topic}_domain")          # raw CSVs, not the _domain ones
    

    dataset = dataset_csv(folder=f"Data/Problems/{topic}_domain", meta=topic, include_boundary_type=True, orientation_augmentation=None)

    cfg = config["Stats"][dataset.meta]

    
    rows = []
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f).dropna(subset=["u (m/s)", "v (m/s)", "p (Pa)"])
        u, v, p = (df[c].to_numpy(float) for c in ("u (m/s)", "v (m/s)", "p (Pa)"))
        # import pdb; pdb.set_trace();
        re = float(re_map[f.stem])

        u_nd, v_nd, p_nd = normalise_case(u, v, p, re)

        q = np.nanpercentile(p_nd, [0.5, 50, 99.5])
        rows.append((re, *q, np.nanpercentile(np.hypot(u_nd, v_nd), 99.5)))

    out = pd.DataFrame(rows, columns=["Re", "p_0.5", "p_50", "p_99.5", "speed_99.5"]).sort_values("Re")
    print(out.to_string(index=False))

    for case_index in range(min(10, len(dataset))):
        selected = dataset.all_pths[case_index]
        uvp_grid, number, mask, wall_mask, uv_mask, boundary_type = dataset[case_index]

        u = from_unit_range(
            uvp_grid[0],
            cfg["U_CLIP_MIN"],
            cfg["U_CLIP_MAX"]
        )

        v = from_unit_range(
            uvp_grid[1],
            cfg["V_CLIP_MIN"],
            cfg["V_CLIP_MAX"]
        )

        P = from_unit_range(
            uvp_grid[2],
            cfg["P_CLIP_MIN"],
            cfg["P_CLIP_MAX"]
        )

        Re = float(number * cfg["Re_Std"] + cfg["Re_Mean"])
        print(Re, P.min(), P.max())

        m = mask
        w_m = wall_mask

        mag = np.sqrt(u**2 + v**2)


        # Physics residuals

        # Residuals use nondimensional fields and the actual Wall_Bump aspect
        # ratio. Dataset coordinates span the longer physical side on [0,1].
        raw_path = folder / f"{selected.stem}.csv"
        raw = pd.read_csv(raw_path)
        raw = raw.dropna(subset=["x", "y", "u (m/s)", "v (m/s)", "p (Pa)"])
        x_raw = raw["x"].to_numpy(float)
        y_raw = raw["y"].to_numpy(float)
        length_scale = max(np.ptp(x_raw), np.ptp(y_raw))
        # In these curved meshes, only one cell may lie at the exact maximum
        # x. Infer the regular vertical cell-centre rows from repeated y values
        # across the mesh, then add half a cell above the top row (the bottom
        # wall is at y=0).
        y_rounded = np.round(y_raw, decimals=8)
        y_counts = pd.Series(y_rounded).value_counts()
        common_y = np.sort(y_counts[y_counts >= 0.5 * y_counts.max()].index.to_numpy())
        if common_y.size < 2:
            raise ValueError(f"Cannot infer vertical mesh spacing from {raw_path}")
        cell_dy = float(np.median(np.diff(common_y)))
        channel_height = float(common_y[-1] + 0.5 * cell_dy)
        dx_nd = length_scale / channel_height / (u.shape[1] - 1)
        dy_nd = length_scale / channel_height / (u.shape[0] - 1)
        u_nd, v_nd, p_nd = normalise_case(u, v, P, Re, mask=m > 0.5)
        div, Rx, Ry = compute_residuals(
            u_nd, v_nd, p_nd, Re=Re, p_blend=True, dx=dx_nd, dy=dy_nd
        )

        # Exclude boundary cells and their immediate neighbours
        # to avoid derivatives crossing the domain boundary
        valid = binary_erosion(m.astype(bool), iterations=2)

        div_median = np.median(np.abs(div[valid]))
        Rx_median = np.median(np.abs(Rx[valid]))
        Ry_median = np.median(np.abs(Ry[valid]))

        div_plot = np.where(valid, div, np.nan)
        Rx_plot = np.where(valid, Rx, np.nan)
        Ry_plot = np.where(valid, Ry, np.nan)



        x_grid = np.linspace(0, 1, u.shape[1])
        y_grid = np.linspace(0, 1, u.shape[0])
        X, Y = np.meshgrid(x_grid, y_grid)

        u_plot = u.copy()
        v_plot = v.copy()
        P_plot = P.copy()
        mag_plot = mag.copy()

        u_plot[m < 0.5] = np.nan
        v_plot[m < 0.5] = np.nan
        P_plot[m < 0.5] = np.nan
        mag_plot[m < 0.5] = np.nan

        fig, axes = plt.subplots(3, 3, figsize=(18/2, 15/2))

        # import pdb; pdb.set_trace()

        cf = axes[0, 0].contourf(X, Y, u_plot, levels=50, cmap="jet")
        # axes[0, 0].scatter(wall_mask, marker = "x")
        axes[0, 0].set_title("U Velocity")
        axes[0, 0].set_aspect("equal")
        fig.colorbar(cf, ax=axes[0, 0])

        cf = axes[0, 1].contourf(X, Y, v_plot, levels=50, cmap="jet")
        axes[0, 1].set_title("V Velocity")
        axes[0, 1].set_aspect("equal")
        fig.colorbar(cf, ax=axes[0, 1])

        cf = axes[0, 2].contourf(X, Y, P_plot, levels=50, cmap="jet")
        axes[0, 2].set_title("Pressure")
        axes[0, 2].set_aspect("equal")
        fig.colorbar(cf, ax=axes[0, 2])

        cf = axes[1, 0].contourf(X, Y, mag_plot, levels=50, cmap="jet")
        axes[1, 0].set_title("Velocity Magnitude")
        axes[1, 0].set_aspect("equal")
        fig.colorbar(cf, ax=axes[1, 0])
        cf = axes[1, 1].contourf(X, Y, m, levels=[0, 0.5, 1], cmap="gray")
        axes[1, 1].set_title("CFD Mask")
        axes[1, 1].set_aspect("equal")
        fig.colorbar(cf, ax=axes[1, 1])

        for code, marker, label, size in [(1, "x", "wall", 2), (2, "o", "inlet", 10), (3, "s", "outlet", 2), (4, "^", "moving wall", 2)]:
            rr, cc = np.where((boundary_type == code) & (m > 0.5))
            axes[1, 2].scatter(cc / (m.shape[1]-1), rr / (m.shape[0]-1), marker=marker, label=label, s=size)

        axes[1, 2].set_title("Boundary types")
        axes[1, 2].set_aspect("equal")
        axes[1, 2].legend(title="Boundary type", loc="best", fontsize=8)


        # Divergence

        cf = axes[2, 0].contourf(
            X, Y, div_plot,
            levels=50,
            cmap="RdBu_r"
        )

        axes[2, 0].set_title(
            f"Divergence\nMedian |∇·u| = {div_median:.5f}"
        )

        axes[2, 0].set_aspect("equal")
        fig.colorbar(cf, ax=axes[2, 0])


        # Momentum residual

        cf = axes[2, 1].contourf(
            X, Y, Rx_plot,
            levels=50,
            cmap="RdBu_r"
        )

        axes[2, 1].set_title(
            f"X-Momentum Residual\nMedian |Rx| = {Rx_median:.5f}"
        )

        axes[2, 1].set_aspect("equal")
        fig.colorbar(cf, ax=axes[2, 1])


        cf = axes[2, 2].contourf(
            X, Y, Ry_plot,
            levels=50,
            cmap="RdBu_r"
        )

        axes[2, 2].set_title(
            f"Y-Momentum Residual\nMedian |Ry| = {Ry_median:.5f}"
        )

        axes[2, 2].set_aspect("equal")
        fig.colorbar(cf, ax=axes[2, 2])


        plt.tight_layout()
        plt.show()
