"""
Usage (run from CFD_DiT/training/):
    python infer.py --dataset Backward_Facing_Step --solver ddim --steps 20 --re 134
Saves one PNG: u, v, speed magnitude, p, divergence, and momentum residual.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")                       # no display on the cluster
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from VAE import VAE
from DiT_model import DiT
from DDPM import LinearNoiseScheduler
from training import latent_mask_from_pixel
from Data.dataset_cfd import dataset_csv

config = json.load(open(ROOT / "config" / "config.json"))


def from_unit_range(y, lo, hi):
    return (y + 1.0) / 2.0 * (hi - lo) + lo


@torch.no_grad()
def sample(dit, vae, scheduler, solver, steps, log_re, ds_id, cond, mask_px, device, seed):
    torch.manual_seed(seed)
    m = latent_mask_from_pixel(mask_px, (32, 32))                  # (1,1,32,32)
    xt = torch.randn(1, 4, 32, 32, device=device) * m              # noise inside, 0 outside
    n = torch.tensor([log_re], dtype=torch.float32, device=device)

    if solver == "ddim":
        ts = torch.linspace(0, scheduler.num_timesteps - 1, steps).long().flip(0).tolist()
        ts.append(-1)
    elif solver == "ddpm":                                        # ddpm: always the full chain
        ts = list(range(scheduler.num_timesteps - 1, -1, -1)) + [-1]
    else:
        raise ValueError(f"Unsupported solver: {solver}")

    model_calls = 0
    for i in tqdm(range(len(ts) - 1)):
        t, t_prev = ts[i], ts[i + 1]
        t_b = torch.full((1,), t, device=device, dtype=torch.long)
        pred = dit(xt, t_b, n, cond, ds_id) * m
        model_calls += 1
        if solver == "ddim":
            xt, _ = scheduler.ddim_step(xt, pred, t, t_prev, eta=0.0)
        else:
            xt, _ = scheduler.ddpm_step(xt, pred, t)
        xt = xt * m
    return vae.decode(xt), model_calls                             # (1,3,256,256) normalised


@torch.no_grad()
def sample_heun(latent_grid_size, dit, vae, device, scheduler, number,
                num_steps=20, seed=None, cond=None, mask_px=None, ds_id=None):
    """Sample with Heun's second-order update in the DDIM probability-flow ODE."""
    if seed is not None:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
    if cond is None or mask_px is None or ds_id is None:
        raise ValueError("Heun sampling requires cond, mask_px, and ds_id")

    cond = cond.to(device=device, dtype=torch.float32)
    m = latent_mask_from_pixel(mask_px, (latent_grid_size, latent_grid_size))
    xt = torch.randn((1, 4, latent_grid_size, latent_grid_size), device=device) * m
    number_tensor = torch.as_tensor(number, dtype=torch.float32, device=device).reshape(1)
    alphas = scheduler.alpha_cum_prod.to(device)
    step_indices = torch.linspace(
        scheduler.num_timesteps - 1, 0, num_steps, device=device
    ).round().long()

    total_calls = 0
    for idx in tqdm(range(len(step_indices) - 1)):
        t = int(step_indices[idx].item())
        t_next = int(step_indices[idx + 1].item())
        dt = float(t_next - t)
        t_tensor = torch.tensor([t], device=device, dtype=torch.long)
        t_next_tensor = torch.tensor([t_next], device=device, dtype=torch.long)

        noise_t = dit(xt, t_tensor, number_tensor, cond, ds_id) * m
        total_calls += 1
        k1 = scheduler.ddim_ode_derivative(xt, noise_t, t)
        xt_pred = (xt + dt * k1) * m

        noise_next = dit(xt_pred, t_next_tensor, number_tensor, cond, ds_id) * m
        total_calls += 1
        k2 = scheduler.ddim_ode_derivative(xt_pred, noise_next, t_next)

        xt = (xt + 0.5 * dt * (k1 + k2)) * m

    # Convert the final noisy state to x0 at the last sampled timestep.
    t_final = int(step_indices[-1].item())
    t_final_tensor = torch.tensor([t_final], device=device, dtype=torch.long)
    noise_final = dit(xt, t_final_tensor, number_tensor, cond, ds_id) * m
    total_calls += 1
    alpha_final = alphas.to(dtype=xt.dtype)[t_final]
    x0_pred = (xt - torch.sqrt(1.0 - alpha_final) * noise_final) / torch.sqrt(alpha_final)
    x0_pred = torch.clamp(x0_pred, -4, 4) * m
    return vae.decode(x0_pred), total_calls


def residuals(u, v, p, re, domain, grid=256):
    dx = 1.0 / (grid - 1)
    du_dy, du_dx = np.gradient(u, dx)
    dv_dy, dv_dx = np.gradient(v, dx)
    dp_dy, dp_dx = np.gradient(p, dx)
    lap_u = np.gradient(du_dx, dx, axis=1) + np.gradient(du_dy, dx, axis=0)
    lap_v = np.gradient(dv_dx, dx, axis=1) + np.gradient(dv_dy, dx, axis=0)
    div = du_dx + dv_dy
    rx = u * du_dx + v * du_dy + dp_dx - lap_u / re
    ry = u * dv_dx + v * dv_dy + dp_dy - lap_v / re
    mom = np.sqrt(rx ** 2 + ry ** 2)
    interior = binary_erosion(domain, iterations=3)
    if not interior.any():
        interior = domain
    return div, mom, float(np.median(np.abs(div[interior]))), float(np.median(mom[interior]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Backward_Facing_Step")
    ap.add_argument("--solver", choices=["ddim", "ddpm", "heun"], default="ddim")
    ap.add_argument("--steps", type=int, default=20, help="sampling steps (ignored for ddpm)")
    ap.add_argument("--re", type=float, required=True)
    ap.add_argument("--geom_idx", type=int, default=0, help="which dataset sample supplies the geometry")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--lora-adapter", default=None,
                    help="optional adapter-only checkpoint produced by training.train_lora")
    ap.add_argument("--foundation", default=None,
                    help="base DiT checkpoint override when loading a LoRA adapter")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = list(config["Datasets"].keys())                        # same order as training
    ds_id = torch.tensor([names.index(a.dataset)], device=device)
    dataset_cfg = config["Datasets"][a.dataset]
    meta = dataset_cfg.get("meta", a.dataset)
    s = config["Stats"][meta]

    adapter = None
    if a.lora_adapter:
        adapter_path = Path(a.lora_adapter)
        if not adapter_path.is_absolute():
            adapter_path = ROOT / adapter_path
        adapter = torch.load(adapter_path, map_location="cpu")
        if adapter.get("format") != "cfd_dit_lora_v1":
            raise ValueError(f"Unsupported LoRA adapter checkpoint: {adapter_path}")
        if list(adapter.get("dataset_order", [])) != names:
            raise ValueError(
                "Inference config dataset order differs from the adapter checkpoint. "
                f"Adapter={adapter.get('dataset_order')}, config={names}"
            )

    scheduler = LinearNoiseScheduler(config["Scheduler"]["num_timesteps"],
                                     config["Scheduler"]["beta_start"],
                                     config["Scheduler"]["beta_end"])

    vae = VAE(device=device, freeze=True, scaling_factor=config["VAE"]["scaling_factor"],
              path=f"{ROOT}/pretrained/sd-vae-ft-mse")
    vae.load_state_dict(torch.load(f"{ROOT}/{config['saves']['VAE_Path']}", map_location=device))
    vae = vae.to(device).eval()

    d = config["DiT"]
    dit = DiT(d_model=d["d_model"], patch_size=d["patch_size"], grid_size=d["grid_size"],
              g_channels=d["g_channels"], timestep_emb_dim=d["timestep_emb_dim"],
              number_emb_dim=d["number_emb_dim"], num_layers=d["num_layers"],
              num_heads=d["num_heads"], num_datasets=len(names),
              lora_rank=adapter["rank"] if adapter else 0,
              lora_alpha=adapter["alpha"] if adapter else 16.0,
              lora_dropout=adapter.get("dropout", 0.05) if adapter else 0.05).to(device)

    foundation_path = a.foundation or (adapter.get("base_checkpoint") if adapter else None)
    foundation_path = Path(foundation_path) if foundation_path else ROOT / config["saves"]["DiT_Path"]
    if not foundation_path.is_absolute():
        foundation_path = ROOT / foundation_path
    ckpt = torch.load(foundation_path, map_location=device)
    base_state = ckpt.get("ema", ckpt.get("model", ckpt))
    if adapter:
        missing, unexpected = dit.load_state_dict(base_state, strict=False) # _lora_ weights will be random, 
                                                                            # filled later in `dit.load_state_dict(adapter_state, strict=False)`
        if unexpected or any("_lora_" not in name for name in missing):
            raise RuntimeError(f"Foundation checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        # New checkpoints include the unaveraged trained factors. Prefer them
        # because the full-model EMA decay can suppress short LoRA runs.
        adapter_state = adapter.get("lora", adapter.get("lora_ema", {}))
        loaded = dit.load_state_dict(adapter_state, strict=False)
        if loaded.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in LoRA adapter: {loaded.unexpected_keys}")
        if not adapter_state:
            raise RuntimeError("LoRA adapter checkpoint contains no adapter weights")
    else:
        dit.load_state_dict(base_state, strict=True)
    dit.eval()

    # Geometry mask and boundary classes come from a real sample; its Re is ignored.
    folder = dataset_cfg["folder"]
    ds = dataset_csv(
        folder=f"{ROOT}/Data/Problems/{folder}",
        meta=meta,
        include_boundary_type=True,
        orientation_augmentation=None,
        random_shift=False,
    )
    target_norm, target_re_norm, mask, wall, _, boundary_type = ds[a.geom_idx]
    mask_px = torch.as_tensor(mask).float().unsqueeze(0).to(device)          # (1,H,W)
    class_ids = torch.as_tensor(boundary_type).long().to(device)
    cond = torch.nn.functional.one_hot(class_ids, num_classes=5)[..., 1:]
    cond = cond.permute(2, 0, 1).unsqueeze(0).float()                        # (1,4,H,W)

    log_re = float(np.log10(a.re) - 2.5)                           # same transform as training
    if device == "cuda":
        torch.cuda.synchronize()
    inference_start = time.perf_counter()
    if a.solver == "heun":
        sampled, model_calls = sample_heun(
            d["grid_size"], dit, vae, device, scheduler, log_re,
            num_steps=a.steps, seed=a.seed, cond=cond, mask_px=mask_px, ds_id=ds_id,
        )
    else:
        sampled, model_calls = sample(
            dit, vae, scheduler, a.solver, a.steps, log_re, ds_id,
            cond, mask_px, device, a.seed,
        )
    if device == "cuda":
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start
    print(f"Inference time (sampling + VAE decode): {inference_seconds:.3f} s")
    print(f"Total DiT model calls: {model_calls}")
    img = sampled[0].cpu().numpy()

    u = from_unit_range(img[0], s["U_CLIP_MIN"], s["U_CLIP_MAX"])
    v = from_unit_range(img[1], s["V_CLIP_MIN"], s["V_CLIP_MAX"])
    p = from_unit_range(img[2], s["P_CLIP_MIN"], s["P_CLIP_MAX"])
    domain = mask_px[0].cpu().numpy().astype(bool)

    # Keep the legacy pressure representation directly in Pa.
    pressure_label = "p (legacy Pa)"

    div, mom, div_med, mom_med = residuals(u, v, p, a.re, domain)
    speed = np.hypot(u, v)
    hide = lambda x: np.where(domain, x, np.nan)

    target_norm = np.asarray(target_norm)
    target_u = from_unit_range(target_norm[0], s["U_CLIP_MIN"], s["U_CLIP_MAX"])
    target_v = from_unit_range(target_norm[1], s["V_CLIP_MIN"], s["V_CLIP_MAX"])
    target_p = from_unit_range(target_norm[2], s["P_CLIP_MIN"], s["P_CLIP_MAX"])
    target_speed = np.hypot(target_u, target_v)
    n_valid = max(int(domain.sum()), 1)
    rmse = lambda pred, ref: float(np.sqrt(np.square(pred[domain] - ref[domain]).sum() / n_valid))
    reference_re = float(target_re_norm * s["Re_Std"] + s["Re_Mean"])
    re_matches = np.isclose(reference_re, a.re, rtol=1e-6, atol=1e-6)
    if re_matches:
        rmse_u, rmse_v = rmse(u, target_u), rmse(v, target_v)
        rmse_speed, rmse_p = rmse(speed, target_speed), rmse(p, target_p)
        print(
            f"RMSE vs matching dataset sample (Re={reference_re:g}; fluid cells={n_valid}): "
            f"u={rmse_u:.6g} m/s, v={rmse_v:.6g} m/s, "
            f"|V|={rmse_speed:.6g} m/s, p={rmse_p:.6g} Pa"
        )
    else:
        print(
            f"No matching ground truth: selected sample Re={reference_re:g}, "
            f"requested Re={a.re:g}. Actual and absolute-difference rows omitted."
        )
    print(
        f"Residual medians (interior): |div u|={div_med:.6g} s^-1; "
        f"|momentum residual|={mom_med:.6g} m/s^2"
    )

    panels = [(u, "u (m/s)", "jet"), (v, "v (m/s)", "jet"),
              (speed, "Velocity magnitude (m/s)", "turbo"), (p, pressure_label, "jet"),
              (div, f"divergence (s$^{{-1}}$)\nmedian |div| = {div_med:.4f} s$^{{-1}}$", "seismic"),
              (mom, f"momentum residual (m/s$^2$)\nmedian = {mom_med:.4f} m/s$^2$", "seismic")]

    panels_by_row = [panels]
    row_labels = ["Prediction"]
    if re_matches:
        target_div, target_mom, target_div_med, target_mom_med = residuals(
            target_u, target_v, target_p, a.re, domain
        )
        print(
            "Residual median comparison (prediction − actual baseline): "
            f"div={div_med:.6g} − {target_div_med:.6g} = "
            f"{div_med - target_div_med:+.6g} s^-1; "
            f"momentum={mom_med:.6g} − {target_mom_med:.6g} = "
            f"{mom_med - target_mom_med:+.6g} m/s^2"
        )
        actual_panels = [
            (target_u, "u (m/s)", "jet"),
            (target_v, "v (m/s)", "jet"),
            (target_speed, "Velocity magnitude (m/s)", "turbo"),
            (target_p, pressure_label, "jet"),
            (target_div, f"divergence (s$^{{-1}}$)\nmedian |div| = {target_div_med:.4f} s$^{{-1}}$", "seismic"),
            (target_mom, f"momentum residual (m/s$^2$)\nmedian = {target_mom_med:.4f} m/s$^2$", "seismic"),
        ]
        difference_panels = [
            (np.abs(u - target_u), "|u prediction - actual| (m/s)", "magma"),
            (np.abs(v - target_v), "|v prediction - actual| (m/s)", "magma"),
            (np.abs(speed - target_speed), "||V| prediction - actual| (m/s)", "magma"),
            (np.abs(p - target_p), "|p prediction - actual| (Pa)", "magma"),
            (np.abs(div - target_div), "|divergence difference| (s$^{-1}$)", "magma"),
            (np.abs(mom - target_mom), "|momentum residual difference| (m/s$^2$)", "magma"),
        ]
        panels_by_row.extend([actual_panels, difference_panels])
        row_labels.extend(["Actual", "Absolute difference"])

    x = np.linspace(0, 1, 256)
    fig, axes = plt.subplots(len(panels_by_row), 6, figsize=(31, 5 * len(panels_by_row)), squeeze=False)
    for row_index, row_panels in enumerate(panels_by_row):
        for column_index, (arr, title, cmap) in enumerate(row_panels):
            ax = axes[row_index, column_index]
            c = ax.contourf(x, x, hide(arr), levels=100, cmap=cmap)
            fig.colorbar(c, ax=ax, shrink=0.85)
            ax.set_title(title)
            ax.set_aspect("equal")
        axes[row_index, 0].set_ylabel(row_labels[row_index])
    steps_txt = "1000 (full)" if a.solver == "ddpm" else a.steps
    fig.suptitle(f"{a.dataset} | Re={a.re:g} | {a.solver} | steps={steps_txt} | seed={a.seed}")
    plt.tight_layout()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.dataset}_{a.solver}_{a.steps}_Re{a.re:g}.png"
    plt.savefig(path, dpi=150)
    print(f"saved {path}  | div median={div_med:.5f}  mom median={mom_med:.5f}")


if __name__ == "__main__":
    main()
