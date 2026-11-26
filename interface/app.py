"""Local browser interface for drawing CFD conditions and running DiT inference."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RESULTS_DIR = UI_DIR / "results"
CONFIG = json.loads((ROOT / "config" / "config.json").read_text())
PRESETS = json.loads((UI_DIR / "model_presets.json").read_text())
GRID = 256
MODEL_CACHE: dict[tuple[str, ...], tuple[torch.nn.Module, object, object, str]] = {}
MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _safe_model_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    models_root = (ROOT / "models").resolve()
    if models_root not in path.parents or not path.is_file() or path.suffix.lower() != ".pth":
        raise ValueError(f"Checkpoint must be an existing .pth file under models/: {relative}")
    return path


def _checkpoint_files() -> tuple[list[str], list[str]]:
    bases, adapters = [], []
    for path in sorted((ROOT / "models").rglob("*.pth")):
        rel = path.relative_to(ROOT).as_posix()
        low = path.stem.lower()
        if "vae" in low:
            continue
        if "lora" in low or "adapter" in low:
            adapters.append(rel)
        else:
            bases.append(rel)
    return bases, adapters


def _preset_for_path(relative: str) -> str:
    low = Path(relative).stem.lower()
    if "xl" in low or "extralarge" in low:
        return "DiT-ExtraLarge"
    if re.search(r"(^|[_-])b($|[_-])", low) or "base" in low:
        return "DiT-Base"
    for name in PRESETS:
        token = name.split("-")[-1].lower()
        if token in low:
            return name
    return "DiT-ExtraLarge" if CONFIG["DiT"]["d_model"] == 1152 else "DiT-Base"


def _catalog() -> dict:
    bases, adapters = _checkpoint_files()
    return {
        "base_models": bases,
        "adapters": adapters,
        "datasets": list(CONFIG["Datasets"]),
        "presets": PRESETS,
        "device": DEVICE,
        "vae_found": (ROOT / CONFIG["saves"]["VAE_Path"]).is_file(),
        "base_found": bool(bases),
    }


def _dataset_folder(dataset: str) -> Path:
    if dataset not in CONFIG["Datasets"]:
        raise ValueError("Select a configured physics dataset")
    folder = (ROOT / "Data" / "Problems" / CONFIG["Datasets"][dataset]["folder"]).resolve()
    problems = (ROOT / "Data" / "Problems").resolve()
    if problems not in folder.parents or not folder.is_dir():
        raise ValueError(f"Dataset folder is missing for {dataset}")
    return folder


def _dataset_meta(dataset: str) -> str:
    if dataset not in CONFIG["Datasets"]:
        raise ValueError("Select a configured physics dataset")
    return CONFIG["Datasets"][dataset].get("meta", dataset)


def _dataset_cases(dataset: str) -> list[dict]:
    folder = _dataset_folder(dataset)
    meta = _dataset_meta(dataset)
    paths = sorted(folder.glob("*.csv"))
    stems = {path.stem for path in paths}
    map_paths = sorted((ROOT / "Data" / "Problems").glob("*.json"))
    candidates = []
    for re_path in map_paths:
        try:
            re_map = json.loads(re_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        overlap = len(stems.intersection(re_map))
        if overlap:
            preferred = re_path.stem == meta
            candidates.append((overlap, preferred, re_map))
    re_map = max(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else {}
    return [{"file": path.name,
             "reynolds": float(re_map[path.stem]) if path.stem in re_map else None}
            for path in paths]


def _load_dataset_case(dataset: str, case_file: str, seed: int = 0,
                       include_fields: bool = False,
                       randomize_orientation: bool = False) -> tuple:
    """Load a dataset case, optionally including its u/v/p reference fields."""
    cases = _dataset_cases(dataset)
    case = next((item for item in cases if item["file"] == Path(case_file).name), None)
    if case is None or case_file != Path(case_file).name:
        raise ValueError("Choose a valid CSV case from the selected dataset")
    folder = _dataset_folder(dataset)
    selected_path = (folder / case["file"]).resolve()
    df = pd.read_csv(selected_path)
    n = GRID
    cfg = CONFIG["Stats"][_dataset_meta(dataset)]
    u = pd.to_numeric(df["u (m/s)"], errors="coerce").to_numpy(dtype=np.float32).reshape(n, n)
    v = pd.to_numeric(df["v (m/s)"], errors="coerce").to_numpy(dtype=np.float32).reshape(n, n)
    p = pd.to_numeric(df["p (Pa)"], errors="coerce").to_numpy(dtype=np.float32).reshape(n, n)
    mask_values = pd.to_numeric(df["mask"], errors="coerce").to_numpy(dtype=np.float32)
    mask = (np.isfinite(mask_values) & (mask_values > 0.5)).reshape(n, n)
    mask &= ~np.isnan(u) & ~np.isnan(v) & ~np.isnan(p)
    if "boundary_type" in df.columns:
        labels = (pd.to_numeric(df["boundary_type"], errors="coerce").fillna(0)
                  .to_numpy(dtype=np.uint8).reshape(n, n))
    else:
        from scipy.ndimage import binary_erosion as erode
        edge = mask & ~erode(mask)
        wall = np.isclose(u, 0.0, atol=0.1) & np.isclose(v, 0.0, atol=0.1)
        inlet = np.isclose(u, 1.0, atol=0.1) & np.isclose(v, 0.0, atol=0.1)
        labels = np.zeros((n, n), dtype=np.uint8)
        labels[edge & wall] = 1
        labels[edge & inlet] = 2
    # Match dataset_csv's one-axis random translation, seeded by infer.py.
    random_state = np.random.get_state()
    orientation = "unchanged"
    try:
        np.random.seed(int(seed))
        ys, xs = np.where(mask)
        if len(ys):
            x_lo, x_hi = -xs.min(), n - 1 - xs.max()
            y_lo, y_hi = -ys.min(), n - 1 - ys.max()
            axes_with_room = []
            if x_hi - x_lo > 0:
                axes_with_room.append("x")
            if y_hi - y_lo > 0:
                axes_with_room.append("y")
            dx = dy = 0
            if axes_with_room:
                if np.random.choice(axes_with_room) == "x":
                    dx = np.random.randint(x_lo, x_hi + 1)
                else:
                    dy = np.random.randint(y_lo, y_hi + 1)
            if dx or dy:
                mask = np.roll(mask, shift=(dy, dx), axis=(0, 1))
                labels = np.roll(labels, shift=(dy, dx), axis=(0, 1))
                u = np.roll(u, shift=(dy, dx), axis=(0, 1))
                v = np.roll(v, shift=(dy, dx), axis=(0, 1))
                p = np.roll(p, shift=(dy, dx), axis=(0, 1))
        if randomize_orientation:
            orientation = str(np.random.choice((
                "rotate_ccw", "rotate_cw", "horizontal_flip"
            )))
            old_u, old_v = u, v
            if orientation == "rotate_ccw":
                u, v = -np.rot90(old_v, 3), np.rot90(old_u, 3)
                k = 3
            elif orientation == "rotate_cw":
                u, v = np.rot90(old_v, 1), -np.rot90(old_u, 1)
                k = 1
            elif orientation == "horizontal_flip":
                u, v = -np.flip(old_u, axis=1), np.flip(old_v, axis=1)
                k = None
            else:
                k = None
            if k is not None:
                mask = np.rot90(mask, k)
                labels = np.rot90(labels, k)
                p = np.rot90(p, k)
            elif orientation == "horizontal_flip":
                mask = np.flip(mask, axis=1)
                labels = np.flip(labels, axis=1)
                p = np.flip(p, axis=1)
            mask = np.ascontiguousarray(mask)
            labels = np.ascontiguousarray(labels)
            u, v, p = (np.ascontiguousarray(a) for a in (u, v, p))
    finally:
        np.random.set_state(random_state)
    if mask.shape != (GRID, GRID) or labels.shape != (GRID, GRID):
        raise ValueError(f"Dataset case must resolve to a {GRID}×{GRID} mask and boundary map")
    if include_fields:
        return mask, labels, case["reynolds"], u, v, p, orientation
    return mask, labels, case["reynolds"], orientation


def _model_state(checkpoint: dict) -> dict:
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    if not isinstance(state, dict) or "ds_embed.weight" not in state:
        raise ValueError("The selected file is not a recognized DiT foundation checkpoint")
    return state


def _load_model(base_rel: str, adapter_rels: list[str], adapter_mix: float, preset_name: str):
    adapter_rels = [item for item in adapter_rels if item]
    if len(adapter_rels) > 2 or len(set(adapter_rels)) != len(adapter_rels):
        raise ValueError("Choose one or two distinct LoRA adapters")
    if not 0.0 <= adapter_mix <= 1.0 or not np.isfinite(adapter_mix):
        raise ValueError("LoRA blend weight must be between 0 and 1")
    key = (base_rel, "|".join(adapter_rels), f"{adapter_mix:.6f}", preset_name, DEVICE)
    with MODEL_LOCK:
        if key in MODEL_CACHE:
            return MODEL_CACHE[key]
        # Keep only one loaded architecture in memory; ExtraLarge checkpoints
        # can otherwise retain enough GPU memory to block the next selection.
        MODEL_CACHE.clear()

        from DiT_model import DiT
        from DDPM import LinearNoiseScheduler
        from VAE import VAE

        preset = PRESETS[preset_name]
        base_path = _safe_model_path(base_rel)
        base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        base_state = _model_state(base_ckpt)
        d_model = int(base_state["ds_embed.weight"].shape[1])
        layer_ids = [int(m.group(1)) for name in base_state
                     if (m := re.match(r"layers\.(\d+)\.", name))]
        num_layers = max(layer_ids, default=-1) + 1
        if d_model != preset["d_model"] or num_layers != preset["num_layers"]:
            raise ValueError(
                f"Checkpoint shape does not match {preset_name}: found d_model={d_model}, "
                f"layers={num_layers}; preset expects d_model={preset['d_model']}, "
                f"layers={preset['num_layers']}. Choose the matching preset or update "
                "interface/model_presets.json."
            )
        saved_order = base_ckpt.get("dataset_order") if isinstance(base_ckpt, dict) else None
        names = list(CONFIG["Datasets"])
        if saved_order is not None and list(saved_order) != names:
            raise ValueError(f"Foundation dataset_order {saved_order} differs from config order {names}")
        if tuple(base_state["ds_embed.weight"].shape) != (len(names), d_model):
            raise ValueError(
                "Foundation dataset embedding row count differs from config/config.json. "
                "Keep dataset order and count compatible with the trained checkpoint."
            )

        adapters = []
        adapter_weights = ([1.0] if len(adapter_rels) == 1 else
                           [1.0 - adapter_mix, adapter_mix] if len(adapter_rels) == 2 else [])
        for adapter_rel in adapter_rels:
            adapter_path = _safe_model_path(adapter_rel)
            adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
            if not isinstance(adapter, dict) or adapter.get("format") != "cfd_dit_lora_v1":
                raise ValueError(f"{adapter_rel} is not a CFD DiT LoRA adapter")
            adapter_order = list(adapter.get("dataset_order", []))
            if adapter_order and adapter_order != names:
                raise ValueError(f"Adapter dataset order {adapter_order} differs from config order {names}")
            trained_base = adapter.get("base_checkpoint")
            if trained_base and Path(trained_base).name != base_path.name:
                raise ValueError(
                    f"Adapter {Path(adapter_rel).name} was trained from {Path(trained_base).name}, "
                    f"but the selected foundation is {base_path.name}"
                )
            adapters.append(adapter)
        rank = sum(int(adapter["rank"]) for adapter in adapters)
        alpha = float(rank) if rank else 16.0
        dropout = 0.0 if adapters else 0.05

        d = CONFIG["DiT"]
        dit = DiT(
            d_model=d_model, patch_size=d["patch_size"], grid_size=d["grid_size"],
            g_channels=d["g_channels"], timestep_emb_dim=d_model,
            number_emb_dim=d_model, num_layers=num_layers, num_heads=preset["num_heads"],
            num_datasets=len(names), use_ckpt=False,
            lora_rank=rank, lora_alpha=alpha, lora_dropout=dropout,
        ).to(DEVICE)
        if not adapters:
            dit.load_state_dict(base_state, strict=True)
        else:
            missing, unexpected = dit.load_state_dict(base_state, strict=False)
            if unexpected or any("_lora_" not in name for name in missing):
                raise ValueError(f"Foundation checkpoint mismatch: missing={missing}, unexpected={unexpected}")
            expected_lora = {name for name in dit.state_dict() if "_lora_" in name}
            states = [adapter.get("lora", adapter.get("lora_ema", {})) for adapter in adapters]
            for adapter_rel, adapter_state in zip(adapter_rels, states):
                if set(adapter_state) != expected_lora:
                    absent = sorted(expected_lora - set(adapter_state))
                    extra = sorted(set(adapter_state) - expected_lora)
                    raise ValueError(
                        f"Adapter {Path(adapter_rel).name} keys mismatch; "
                        f"missing={absent[:8]}, extra={extra[:8]}"
                    )
            merged_state = {}
            for name in expected_lora:
                factors = []
                for adapter, adapter_state, weight in zip(adapters, states, adapter_weights):
                    factor = adapter_state[name].float()
                    if name.endswith("_lora_B"):
                        factor = factor * (float(adapter["alpha"]) / int(adapter["rank"])) * weight
                    factors.append(factor)
                dim = 0 if name.endswith("_lora_A") else 1
                merged_state[name] = torch.cat(factors, dim=dim)
            adapter_state = merged_state
            loaded = dit.load_state_dict(adapter_state, strict=False)
            if loaded.unexpected_keys:
                raise ValueError(f"Unexpected adapter keys: {loaded.unexpected_keys}")
        dit.eval()

        vae = VAE(
            device=DEVICE, freeze=True, scaling_factor=CONFIG["VAE"]["scaling_factor"],
            path=str(ROOT / "pretrained" / "sd-vae-ft-mse"),
        )
        vae_path = ROOT / CONFIG["saves"]["VAE_Path"]
        if not vae_path.is_file():
            raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")
        vae.load_state_dict(torch.load(vae_path, map_location=DEVICE, weights_only=False))
        vae.to(DEVICE).eval()
        sc = CONFIG["Scheduler"]
        scheduler = LinearNoiseScheduler(sc["num_timesteps"], sc["beta_start"], sc["beta_end"])
        if len(adapter_rels) == 2:
            adapter_label = (f"{Path(adapter_rels[0]).name} ({adapter_weights[0]:.0%}) + "
                             f"{Path(adapter_rels[1]).name} ({adapter_weights[1]:.0%})")
        else:
            adapter_label = Path(adapter_rels[0]).name if adapter_rels else ""
        result = (dit, vae, scheduler, f"{base_path.name}" + (f" + {adapter_label}" if adapter_label else ""))
        MODEL_CACHE[key] = result
        return result


def _rasterize_geometry(geometry_ops: list[dict], initial_mask: np.ndarray | None = None) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, GRID)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    mask = np.zeros((GRID, GRID), dtype=bool) if initial_mask is None else np.asarray(initial_mask, dtype=bool).copy()
    spacing = 1.0 / (GRID - 1)
    for geometry_op in geometry_ops:
        if geometry_op.get("type") == "polygon":
            vertices = np.asarray(geometry_op.get("points", []), dtype=float)
            if vertices.ndim != 2 or vertices.shape[0] < 3 or vertices.shape[1] != 2:
                raise ValueError("Each polygon needs at least three 2D points")
            if not np.isfinite(vertices).all():
                raise ValueError("Geometry coordinates must be finite")
            inside = PolygonPath(vertices).contains_points(
                points, radius=0.05 * spacing
            ).reshape(GRID, GRID)
            # Match dataset creation's even/odd rule for nested boundary loops.
            mask ^= inside
        elif geometry_op.get("type") == "rectangle":
            bounds = geometry_op.get("bounds", [])
            if len(bounds) != 4:
                raise ValueError("Each rectangle needs x_min, y_min, x_max, y_max bounds")
            x_min, y_min, x_max, y_max = map(float, bounds)
            if not np.isfinite([x_min, y_min, x_max, y_max]).all():
                raise ValueError("Rectangle coordinates must be finite")
            rectangle_mask = ((xx >= x_min) & (xx <= x_max)
                              & (yy >= y_min) & (yy <= y_max))
            operation = geometry_op.get("operation")
            if operation == "union":
                mask |= rectangle_mask
            elif operation == "intersection":
                mask &= rectangle_mask
            else:
                raise ValueError("Rectangle operation must be union or intersection")
        else:
            raise ValueError("Geometry operation must be polygon or rectangle")
    if not mask.any():
        raise ValueError("The geometry operations produced an empty fluid mask")
    return mask


def _boundary_labels(mask: np.ndarray, strokes: list[dict], brush_pixels: int,
                     initial_labels: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    edge = mask & ~binary_erosion(mask)
    if not edge.any():
        raise ValueError("Could not find a geometry boundary")
    labels = (np.zeros((GRID, GRID), dtype=np.uint8) if initial_labels is None
              else np.asarray(initial_labels, dtype=np.uint8).copy())
    labels[~edge] = 0
    brush_width = max(1, int(round(2 * brush_pixels)))
    for stroke in strokes:
        label = int(stroke.get("label", 0))
        points = stroke.get("points", [])
        if label not in (1, 2, 3, 4) or not points:
            continue
        canvas = Image.new("L", (GRID, GRID), 0)
        draw = ImageDraw.Draw(canvas)
        # Geometry arrays use row 0 for y=0. The editor points are already
        # expressed in physical coordinates (y=0 at the bottom), so do not
        # flip y when rasterizing strokes into the geometry mask's coordinates.
        xy = [(int(round(float(p[0]) * (GRID - 1))),
               int(round(float(p[1]) * (GRID - 1)))) for p in points]
        if len(xy) == 1:
            x, y = xy[0]
            r = max(1, brush_width // 2)
            draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
        else:
            draw.line(xy, fill=255, width=brush_width, joint="curve")
            r = max(1, brush_width // 2)
            for x, y in (xy[0], xy[-1]):
                draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
        paint_mask = np.asarray(canvas) > 0
        # A stroke labels only nearby edge pixels. The previous global
        # nearest-label transfer could turn one short stroke into labels on
        # distant, unrelated walls. Unpainted boundary defaults to no-slip.
        labels[edge & paint_mask] = label
    painted_edge = edge & (labels > 0)
    if not painted_edge.any() and initial_labels is None:
        raise ValueError("Paint on or within the brush radius of a geometry edge")
    labels[edge & (labels == 0)] = 1
    coverage = float(painted_edge.sum() / edge.sum())
    return labels, coverage


def _sample(dit, vae, scheduler, labels, mask, physics_dataset: str, reynolds: float,
            steps: int, seed: int, solver: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = list(CONFIG["Datasets"])
    ds_id = torch.tensor([names.index(physics_dataset)], dtype=torch.long, device=DEVICE)
    cond_np = np.eye(5, dtype=np.float32)[labels][..., 1:]
    cond = torch.from_numpy(cond_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    mask_px = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    # Same any-pixel max-pool rule used by training.latent_mask_from_pixel.
    latent_mask = torch.nn.functional.max_pool2d(mask_px, GRID // 32)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    xt = torch.randn((1, 4, 32, 32), device=DEVICE) * latent_mask
    n = torch.tensor([float(np.log10(reynolds) - 2.5)], dtype=torch.float32, device=DEVICE)
    if solver == "ddim":
        timesteps = torch.linspace(0, scheduler.num_timesteps - 1, steps).long().flip(0).tolist()
        timesteps.append(-1)
    else:
        timesteps = list(range(scheduler.num_timesteps - 1, -1, -1)) + [-1]
    with torch.inference_mode():
        for i in range(len(timesteps) - 1):
            t, t_prev = timesteps[i], timesteps[i + 1]
            t_batch = torch.full((1,), t, dtype=torch.long, device=DEVICE)
            pred = dit(xt, t_batch, n, cond, ds_id) * latent_mask
            if solver == "ddim":
                xt, _ = scheduler.ddim_step(xt, pred, t, t_prev, eta=0.0)
            else:
                xt, _ = scheduler.ddpm_step(xt, pred, t)
            xt = xt * latent_mask
        decoded = vae.decode(xt)[0].float().cpu().numpy()
    stats = CONFIG["Stats"][_dataset_meta(physics_dataset)]
    fields = []
    for plane, key in enumerate(("U", "V", "P")):
        lo, hi = stats[f"{key}_CLIP_MIN"], stats[f"{key}_CLIP_MAX"]
        physical = (decoded[plane] + 1.0) / 2.0 * (hi - lo) + lo
        fields.append(np.where(mask, physical, np.nan).astype(np.float32))
    return tuple(fields)


def _plot_field(field: np.ndarray, title: str, cmap: str,
                velocity: tuple[np.ndarray, np.ndarray] | None = None) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=120)
    axis = np.linspace(0, 1, GRID)
    image = ax.contourf(axis, axis, field, levels=64, cmap=cmap)
    if velocity is not None:
        u, v = velocity
        ax.streamplot(
            axis, axis, np.ma.masked_invalid(u), np.ma.masked_invalid(v),
            density=1.0, color="#162b3a", linewidth=0.65, arrowsize=0.8,
            minlength=0.08, zorder=4,
        )
    fig.colorbar(image, ax=ax, shrink=0.88)
    ax.set_aspect("equal")
    ax.set_xlabel("x / domain length")
    ax.set_ylabel("y / domain height")
    ax.set_title(title)
    fig.tight_layout()
    stream = io.BytesIO()
    fig.savefig(stream, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _plot_field_comparison(predicted: np.ndarray, actual: np.ndarray, title: str,
                           cmap: str, symmetric: bool = False,
                           predicted_velocity: tuple[np.ndarray, np.ndarray] | None = None,
                           actual_velocity: tuple[np.ndarray, np.ndarray] | None = None) -> str:
    """Render prediction and reference with a shared color scale, side by side."""
    combined = np.concatenate((predicted[np.isfinite(predicted)], actual[np.isfinite(actual)]))
    if not combined.size:
        levels = np.linspace(-1.0, 1.0, 64)
    elif symmetric:
        limit = max(float(np.max(np.abs(combined))), 1e-8)
        levels = np.linspace(-limit, limit, 64)
    else:
        low, high = float(combined.min()), float(combined.max())
        if np.isclose(low, high):
            delta = max(abs(low) * 1e-6, 1e-8)
            low, high = low - delta, high + delta
        levels = np.linspace(low, high, 64)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=120, sharex=True, sharey=True)
    axis = np.linspace(0, 1, GRID)
    for ax, field, label, velocity in zip(
        axes, (predicted, actual), ("Prediction", "Actual"),
        (predicted_velocity, actual_velocity),
    ):
        image = ax.contourf(axis, axis, field, levels=levels, cmap=cmap, extend="both")
        if velocity is not None:
            u, v = velocity
            ax.streamplot(
                axis, axis, np.ma.masked_invalid(u), np.ma.masked_invalid(v),
                density=1.0, color="#162b3a", linewidth=0.65,
                arrowsize=0, arrowstyle="-", minlength=0.08, zorder=4,
            )
        fig.colorbar(image, ax=ax, shrink=0.88)
        ax.set_aspect("equal")
        ax.set_xlabel("x / domain length")
        ax.set_title(label)
    axes[0].set_ylabel("y / domain height")
    fig.suptitle(title)
    fig.tight_layout()
    stream = io.BytesIO()
    fig.savefig(stream, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _plot_boundary_conditions(mask: np.ndarray, labels: np.ndarray) -> str:
    """Plot classified fluid-boundary pixels with a legend for each BC class."""
    colors = {1: "#4696de", 2: "#55d6be", 3: "#ffba54", 4: "#f06470"}
    names = {1: "No slip", 2: "Inlet", 3: "Outlet", 4: "Moving wall"}
    edge = mask & ~binary_erosion(mask)

    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=120)
    axis = np.linspace(0.0, 1.0, GRID)
    ax.contourf(axis, axis, mask.astype(np.uint8), levels=[-0.5, 0.5, 1.5],
                colors=["#f2f5f7", "#dce8ee"])
    for class_id in (1, 4, 2, 3):
        rows, cols = np.where(edge & (labels == class_id))
        if len(rows):
            ax.scatter(axis[cols], axis[rows], s=7, c=colors[class_id],
                       marker="s", linewidths=0, zorder=3)

    handles = [Line2D([0], [0], marker="o", linestyle="none", color="none",
                      markerfacecolor=colors[class_id], markeredgecolor="none",
                      markersize=7, label=names[class_id])
               for class_id in (1, 4, 2, 3)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.16),
              ncol=4, frameon=False, fontsize=9, handletextpad=0.35,
              columnspacing=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x / domain length")
    ax.set_ylabel("y / domain height")
    ax.set_title("Boundary labels on the fluid edge")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    stream = io.BytesIO()
    fig.savefig(stream, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _derived_fields(u: np.ndarray, v: np.ndarray, p: np.ndarray, mask: np.ndarray,
                    reynolds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute speed and steady incompressible Navier–Stokes diagnostics."""
    # Extend fluid values through the solid while differentiating so the outer
    # mask edge does not create artificial jumps from NaNs to zero.
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    uf, vf, pf = (np.where(mask, field, field[tuple(nearest)]) for field in (u, v, p))
    spacing = 1.0 / (GRID - 1)
    du_dy, du_dx = np.gradient(uf, spacing, spacing)
    dv_dy, dv_dx = np.gradient(vf, spacing, spacing)
    dp_dy, dp_dx = np.gradient(pf, spacing, spacing)
    lap_u = np.gradient(du_dx, spacing, axis=1) + np.gradient(du_dy, spacing, axis=0)
    lap_v = np.gradient(dv_dx, spacing, axis=1) + np.gradient(dv_dy, spacing, axis=0)
    # Residuals use the dimensionless steady momentum equations:
    # u·∇u + ∇p - (1/Re)∇²u = 0.
    rx = uf * du_dx + vf * du_dy + dp_dx - lap_u / reynolds
    ry = uf * dv_dx + vf * dv_dy + dp_dy - lap_v / reynolds
    residual_mask = binary_erosion(mask, iterations=2)
    return (
        np.where(mask, np.hypot(u, v), np.nan).astype(np.float32),
        np.where(mask, dv_dx + du_dy, np.nan).astype(np.float32),
        np.where(residual_mask, rx, np.nan).astype(np.float32),
        np.where(residual_mask, ry, np.nan).astype(np.float32),
    )


def _median_absolute(field: np.ndarray) -> float:
    valid = np.isfinite(field)
    return float(np.median(np.abs(field[valid]))) if valid.any() else float("nan")


def _residual_medians(divergence: np.ndarray, rx: np.ndarray, ry: np.ndarray,
                      magnitude: np.ndarray) -> dict[str, float]:
    return {
        "divergence": _median_absolute(divergence),
        "x_momentum_residual": _median_absolute(rx),
        "y_momentum_residual": _median_absolute(ry),
        "momentum_residual_magnitude": _median_absolute(magnitude),
    }


def _simulate(payload: dict) -> dict:
    geometry_ops = payload.get("geometry_ops", [])
    strokes = payload.get("strokes", [])
    physics_dataset = payload.get("physics_dataset")
    base_rel = payload.get("base_model")
    adapter_rels = [item for item in (payload.get("adapter"), payload.get("adapter_2")) if item]
    adapter_mix = float(payload.get("adapter_mix", 0.5))
    preset_name = payload.get("preset")
    reynolds = float(payload.get("reynolds", 0))
    steps = int(payload.get("steps", 50))
    seed = int(payload.get("seed", 0))
    solver = payload.get("solver", "ddim")
    brush_pixels = int(payload.get("brush_pixels", 5))
    dataset_case = payload.get("dataset_case") or None
    randomize_orientation = bool(payload.get("randomize_orientation", False))
    show_streamlines = bool(payload.get("show_streamlines", False))
    if physics_dataset not in CONFIG["Datasets"]:
        raise ValueError("Select a configured physics dataset")
    if not base_rel:
        raise ValueError("Select a foundation model checkpoint")
    if not preset_name or preset_name not in PRESETS:
        raise ValueError("Select the architecture preset used to train the foundation model")
    if reynolds <= 0 or not np.isfinite(reynolds):
        raise ValueError("Reynolds number must be positive")
    if solver == "ddim" and not 2 <= steps <= 1000:
        raise ValueError("DDIM steps must be between 2 and 1000")
    if solver not in ("ddim", "ddpm"):
        raise ValueError("Solver must be DDIM or DDPM")
    dataset_re = None
    dataset_orientation = "unchanged"
    reference_fields = None
    if dataset_case:
        (base_mask, base_labels, dataset_re, actual_u, actual_v, actual_p,
         dataset_orientation) = _load_dataset_case(
            physics_dataset, dataset_case, seed, include_fields=True,
            randomize_orientation=randomize_orientation,
        )
        reference_fields = (base_mask, actual_u, actual_v, actual_p)
        mask = _rasterize_geometry(geometry_ops, initial_mask=base_mask)
        labels, coverage = _boundary_labels(mask, strokes, brush_pixels, initial_labels=base_labels)
    else:
        if not geometry_ops:
            raise ValueError("Draw geometry or load a mesh and boundary map from a dataset case")
        mask = _rasterize_geometry(geometry_ops)
        labels, coverage = _boundary_labels(mask, strokes, brush_pixels)
        if randomize_orientation:
            dataset_orientation = str(np.random.default_rng(seed).choice((
                "rotate_ccw", "rotate_cw", "horizontal_flip"
            )))
            if dataset_orientation == "rotate_ccw":
                mask, labels = np.rot90(mask, 3), np.rot90(labels, 3)
            elif dataset_orientation == "rotate_cw":
                mask, labels = np.rot90(mask, 1), np.rot90(labels, 1)
            else:
                mask, labels = np.flip(mask, axis=1), np.flip(labels, axis=1)
            mask = np.ascontiguousarray(mask)
            labels = np.ascontiguousarray(labels)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    inference_start = time.perf_counter()
    dit, vae, scheduler, model_label = _load_model(base_rel, adapter_rels, adapter_mix, preset_name)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - inference_start
    sampling_start = time.perf_counter()
    u, v, p = _sample(dit, vae, scheduler, labels, mask, physics_dataset,
                      reynolds, steps, seed, solver)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    sampling_seconds = time.perf_counter() - sampling_start
    inference_seconds = time.perf_counter() - inference_start
    speed, divergence, x_momentum_residual, y_momentum_residual = _derived_fields(
        u, v, p, mask, reynolds
    )
    momentum_residual_magnitude = np.hypot(x_momentum_residual, y_momentum_residual).astype(np.float32)
    prediction_medians = _residual_medians(
        divergence, x_momentum_residual, y_momentum_residual, momentum_residual_magnitude
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_id = uuid.uuid4().hex
    result_path = RESULTS_DIR / f"{result_id}.npz"
    axis = np.linspace(0, 1, GRID, dtype=np.float32)
    np.savez_compressed(result_path, x=axis, y=axis, mask=mask.astype(np.uint8),
                        boundary_type=labels, u=u, v=v, p=p, velocity_magnitude=speed,
                        divergence=divergence, x_momentum_residual=x_momentum_residual,
                        y_momentum_residual=y_momentum_residual,
                        total_momentum_residual_magnitude=momentum_residual_magnitude,
                        reynolds=np.float32(reynolds), physics_dataset=physics_dataset)
    plots = {
        "boundary_conditions": _plot_boundary_conditions(mask, labels),
        "u": _plot_field(u, "Predicted u velocity", "turbo", (u, v) if show_streamlines else None),
        "v": _plot_field(v, "Predicted v velocity", "turbo", (u, v) if show_streamlines else None),
        "speed": _plot_field(speed, "Velocity magnitude", "turbo", (u, v) if show_streamlines else None),
        "p": _plot_field(p, "Predicted pressure", "coolwarm", (u, v) if show_streamlines else None),
        "divergence": _plot_field(divergence, f"Velocity divergence · median |div|={prediction_medians['divergence']:.4g}", "coolwarm"),
        "x_momentum_residual": _plot_field(x_momentum_residual, f"X momentum residual · median |Rx|={prediction_medians['x_momentum_residual']:.4g}", "coolwarm"),
        "y_momentum_residual": _plot_field(y_momentum_residual, f"Y momentum residual · median |Ry|={prediction_medians['y_momentum_residual']:.4g}", "coolwarm"),
        "momentum_residual_magnitude": _plot_field(momentum_residual_magnitude, f"Total momentum residual · median={prediction_medians['momentum_residual_magnitude']:.4g}", "magma"),
    }
    comparison_available = bool(
        reference_fields is not None
        and dataset_re is not None
        and np.isclose(dataset_re, reynolds, rtol=1e-6, atol=1e-6)
    )
    actual_medians = None
    difference_medians = None
    if comparison_available:
        actual_mask, actual_u, actual_v, actual_p = reference_fields
        actual_speed, actual_divergence, actual_rx, actual_ry = _derived_fields(
            actual_u, actual_v, actual_p, actual_mask, reynolds
        )
        actual_momentum_magnitude = np.hypot(actual_rx, actual_ry).astype(np.float32)
        actual_medians = _residual_medians(
            actual_divergence, actual_rx, actual_ry, actual_momentum_magnitude
        )
        common_mask = mask & actual_mask
        actual_panels = {
            "u": (actual_u, "Actual u velocity", "turbo"),
            "v": (actual_v, "Actual v velocity", "turbo"),
            "speed": (actual_speed, "Actual velocity magnitude", "turbo"),
            "p": (actual_p, "Actual pressure", "coolwarm"),
            "divergence": (actual_divergence, f"Actual divergence · median |div|={actual_medians['divergence']:.4g}", "coolwarm"),
            "x_momentum_residual": (actual_rx, f"Actual X momentum · median |Rx|={actual_medians['x_momentum_residual']:.4g}", "coolwarm"),
            "y_momentum_residual": (actual_ry, f"Actual Y momentum · median |Ry|={actual_medians['y_momentum_residual']:.4g}", "coolwarm"),
            "momentum_residual_magnitude": (
                actual_momentum_magnitude,
                f"Actual total momentum · median={actual_medians['momentum_residual_magnitude']:.4g}",
                "magma",
            ),
        }
        predicted_fields = {
            "u": u, "v": v, "speed": speed, "p": p,
            "divergence": divergence,
            "x_momentum_residual": x_momentum_residual,
            "y_momentum_residual": y_momentum_residual,
            "momentum_residual_magnitude": momentum_residual_magnitude,
        }
        plots["comparison"] = {
            key: _plot_field_comparison(
                predicted_fields[key], actual_panels[key][0],
                actual_panels[key][1].removeprefix("Actual "), actual_panels[key][2],
                symmetric=key in {"divergence", "x_momentum_residual", "y_momentum_residual"},
                predicted_velocity=(u, v) if show_streamlines else None,
                actual_velocity=(actual_u, actual_v) if show_streamlines else None,
            )
            for key in predicted_fields
        }
        difference_fields = {
            key: np.where(common_mask & np.isfinite(field) & np.isfinite(actual_panels[key][0]),
                          np.abs(field - actual_panels[key][0]), np.nan)
            for key, field in predicted_fields.items()
        }
        difference_medians = {
            key: _median_absolute(field) for key, field in difference_fields.items()
        }
        plots["absolute_difference"] = {
            key: _plot_field(
                difference_fields[key],
                (f"Absolute difference · median={difference_medians[key]:.4g}"
                 if key in difference_medians
                 else f"Absolute difference: {actual_panels[key][1].removeprefix('Actual ')}"),
                "magma",
            )
            for key in predicted_fields
        }
    return {
        "plots": plots,
        "download": f"/download/{result_id}.npz",
        "model": model_label,
        "device": DEVICE,
        "physics_dataset": physics_dataset,
        "reynolds": reynolds,
        "boundary_coverage": coverage,
        "dataset_case": dataset_case,
        "dataset_case_reynolds": dataset_re,
        "dataset_orientation": dataset_orientation,
        "comparison_available": comparison_available,
        "timing": {
            "model_load_seconds": model_load_seconds,
            "sampling_seconds": sampling_seconds,
            "inference_seconds": inference_seconds,
        },
        "residual_medians": {
            "prediction": prediction_medians,
            "actual": actual_medians,
            "absolute_difference": difference_medians,
        },
        "streamlines": show_streamlines,
        "solver": solver.upper(),
        "steps": steps if solver == "ddim" else scheduler.num_timesteps,
    }


class RequestHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, "text/html; charset=utf-8", (UI_DIR / "index.html").read_bytes())
        elif parsed.path == "/api/catalog":
            self._send(200, "application/json", json.dumps(_catalog()).encode())
        elif parsed.path == "/api/cases":
            try:
                dataset = parse_qs(parsed.query).get("dataset", [""])[0]
                self._send(200, "application/json", json.dumps({"cases": _dataset_cases(dataset)}).encode())
            except Exception as exc:
                self._send(400, "application/json", json.dumps({"error": str(exc)}).encode())
        elif parsed.path.startswith("/download/"):
            name = Path(unquote(parsed.path.removeprefix("/download/"))).name
            path = (RESULTS_DIR / name).resolve()
            if path.parent != RESULTS_DIR.resolve() or not path.is_file() or path.suffix != ".npz":
                self._send(404, "text/plain", b"Result not found")
            else:
                self._send(200, "application/octet-stream", path.read_bytes())
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        route = urlparse(self.path).path
        if route not in ("/api/simulate", "/api/load-case"):
            self._send(404, "text/plain", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            if route == "/api/load-case":
                with INFERENCE_LOCK:
                    mask, labels, reynolds, orientation = _load_dataset_case(
                        payload.get("dataset", ""), payload.get("case", ""),
                        int(payload.get("seed", 0)),
                        randomize_orientation=bool(payload.get("randomize_orientation", False)),
                    )
                response = {"mask": mask.astype(np.uint8).ravel().tolist(),
                            "boundary_type": labels.ravel().tolist(), "reynolds": reynolds,
                            "orientation": orientation}
            else:
                with INFERENCE_LOCK:
                    response = _simulate(payload)
            self._send(200, "application/json", json.dumps(response).encode())
        except Exception as exc:
            self._send(400, "application/json", json.dumps({"error": str(exc)}).encode())

    def log_message(self, fmt, *args):
        print(f"[interface] {self.address_string()} {fmt % args}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    print(f"CFD DiT interface ready at http://{args.host}:{args.port} (device: {DEVICE})")
    server.serve_forever()


if __name__ == "__main__":
    main()
