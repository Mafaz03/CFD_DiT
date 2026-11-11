"""Local browser interface for drawing CFD conditions and running DiT inference."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RESULTS_DIR = UI_DIR / "results"
CONFIG = json.loads((ROOT / "config" / "config.json").read_text())
PRESETS = json.loads((UI_DIR / "model_presets.json").read_text())
GRID = 256
MODEL_CACHE: dict[tuple[str, str, str, str], tuple[torch.nn.Module, object, object, str]] = {}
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


def _model_state(checkpoint: dict) -> dict:
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    if not isinstance(state, dict) or "ds_embed.weight" not in state:
        raise ValueError("The selected file is not a recognized DiT foundation checkpoint")
    return state


def _load_model(base_rel: str, adapter_rel: str | None, preset_name: str):
    key = (base_rel, adapter_rel or "", preset_name, DEVICE)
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

        adapter = None
        rank = 0
        alpha = 16.0
        dropout = 0.05
        if adapter_rel:
            adapter_path = _safe_model_path(adapter_rel)
            adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
            if not isinstance(adapter, dict) or adapter.get("format") != "cfd_dit_lora_v1":
                raise ValueError(f"{adapter_rel} is not a CFD DiT LoRA adapter")
            adapter_order = list(adapter.get("dataset_order", []))
            if adapter_order and adapter_order != names:
                raise ValueError(f"Adapter dataset order {adapter_order} differs from config order {names}")
            rank = int(adapter["rank"])
            alpha = float(adapter["alpha"])
            dropout = float(adapter.get("dropout", 0.05))

        d = CONFIG["DiT"]
        dit = DiT(
            d_model=d_model, patch_size=d["patch_size"], grid_size=d["grid_size"],
            g_channels=d["g_channels"], timestep_emb_dim=d_model,
            number_emb_dim=d_model, num_layers=num_layers, num_heads=preset["num_heads"],
            num_datasets=len(names), use_ckpt=False,
            lora_rank=rank, lora_alpha=alpha, lora_dropout=dropout,
        ).to(DEVICE)
        if adapter is None:
            dit.load_state_dict(base_state, strict=True)
        else:
            missing, unexpected = dit.load_state_dict(base_state, strict=False)
            if unexpected or any("_lora_" not in name for name in missing):
                raise ValueError(f"Foundation checkpoint mismatch: missing={missing}, unexpected={unexpected}")
            adapter_state = adapter.get("lora_ema", {})
            expected_lora = {name for name in dit.state_dict() if "_lora_" in name}
            if set(adapter_state) != expected_lora:
                absent = sorted(expected_lora - set(adapter_state))
                extra = sorted(set(adapter_state) - expected_lora)
                raise ValueError(f"Adapter keys mismatch; missing={absent[:8]}, extra={extra[:8]}")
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
        result = (dit, vae, scheduler, f"{base_path.name}" + (f" + {Path(adapter_rel).name}" if adapter_rel else ""))
        MODEL_CACHE[key] = result
        return result


def _rasterize_geometry(geometry_ops: list[dict]) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, GRID)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    mask = np.zeros((GRID, GRID), dtype=bool)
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


def _boundary_labels(mask: np.ndarray, strokes: list[dict], brush_pixels: int) -> tuple[np.ndarray, float]:
    edge = mask & ~binary_erosion(mask)
    if not edge.any():
        raise ValueError("Could not find a geometry boundary")
    labels = np.zeros((GRID, GRID), dtype=np.uint8)
    painted = np.zeros((GRID, GRID), dtype=np.uint8)
    brush_width = max(1, int(round(2 * brush_pixels)))
    for stroke in strokes:
        label = int(stroke.get("label", 0))
        points = stroke.get("points", [])
        if label not in (1, 2, 3, 4) or not points:
            continue
        canvas = Image.new("L", (GRID, GRID), 0)
        draw = ImageDraw.Draw(canvas)
        xy = [(int(round(float(p[0]) * (GRID - 1))),
               int(round((1.0 - float(p[1])) * (GRID - 1)))) for p in points]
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
        painted[paint_mask & edge] = label
    source = edge & (painted > 0)
    if not source.any():
        raise ValueError("Paint at least one boundary segment with label 1, 2, 3, or 4")
    edge_yx = np.column_stack(np.where(edge))
    source_yx = np.column_stack(np.where(source))
    nearest = cKDTree(source_yx).query(edge_yx, k=1)[1]
    labels[edge] = painted[source][nearest]
    coverage = float(source.sum() / edge.sum())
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
    stats = CONFIG["Stats"][physics_dataset]
    fields = []
    for plane, key in enumerate(("U", "V", "P")):
        lo, hi = stats[f"{key}_CLIP_MIN"], stats[f"{key}_CLIP_MAX"]
        physical = (decoded[plane] + 1.0) / 2.0 * (hi - lo) + lo
        fields.append(np.where(mask, physical, np.nan).astype(np.float32))
    return tuple(fields)


def _plot_field(field: np.ndarray, title: str, cmap: str) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=120)
    axis = np.linspace(0, 1, GRID)
    image = ax.contourf(axis, axis, field, levels=64, cmap=cmap)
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


def _simulate(payload: dict) -> dict:
    geometry_ops = payload.get("geometry_ops", [])
    strokes = payload.get("strokes", [])
    physics_dataset = payload.get("physics_dataset")
    base_rel = payload.get("base_model")
    adapter_rel = payload.get("adapter") or None
    preset_name = payload.get("preset")
    reynolds = float(payload.get("reynolds", 0))
    steps = int(payload.get("steps", 50))
    seed = int(payload.get("seed", 0))
    solver = payload.get("solver", "ddim")
    brush_pixels = int(payload.get("brush_pixels", 5))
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
    if not geometry_ops:
        raise ValueError("Draw at least one polygon or rectangle geometry operation")

    mask = _rasterize_geometry(geometry_ops)
    labels, coverage = _boundary_labels(mask, strokes, brush_pixels)
    dit, vae, scheduler, model_label = _load_model(base_rel, adapter_rel, preset_name)
    u, v, p = _sample(dit, vae, scheduler, labels, mask, physics_dataset,
                      reynolds, steps, seed, solver)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_id = uuid.uuid4().hex
    result_path = RESULTS_DIR / f"{result_id}.npz"
    axis = np.linspace(0, 1, GRID, dtype=np.float32)
    np.savez_compressed(result_path, x=axis, y=axis, mask=mask.astype(np.uint8),
                        boundary_type=labels, u=u, v=v, p=p,
                        reynolds=np.float32(reynolds), physics_dataset=physics_dataset)
    plots = {
        "u": _plot_field(u, "Predicted u velocity", "turbo"),
        "v": _plot_field(v, "Predicted v velocity", "turbo"),
        "p": _plot_field(p, "Predicted pressure", "coolwarm"),
    }
    return {
        "plots": plots,
        "download": f"/download/{result_id}.npz",
        "model": model_label,
        "device": DEVICE,
        "physics_dataset": physics_dataset,
        "reynolds": reynolds,
        "boundary_coverage": coverage,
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
        if urlparse(self.path).path != "/api/simulate":
            self._send(404, "text/plain", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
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
