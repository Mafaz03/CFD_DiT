"""
Usage (run from CFD_DiT/training/):
    python infer.py --dataset Backward_Facing_Step --solver ddim --steps 20 --re 134
Saves one PNG: u, v, p, divergence, momentum residual (medians in the subtitles).
"""
import argparse, json, sys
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
    else:                                                          # ddpm: always the full chain
        ts = list(range(scheduler.num_timesteps - 1, -1, -1)) + [-1]

    for i in tqdm(range(len(ts) - 1)):
        t, t_prev = ts[i], ts[i + 1]
        t_b = torch.full((1,), t, device=device, dtype=torch.long)
        pred = dit(xt, t_b, n, cond, ds_id) * m
        if solver == "ddim":
            xt, _ = scheduler.ddim_step(xt, pred, t, t_prev, eta=0.0)
        else:
            xt, _ = scheduler.ddpm_step(xt, pred, t)
        xt = xt * m
    return vae.decode(xt)                                          # (1,3,256,256) normalised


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
    ap.add_argument("--solver", choices=["ddim", "ddpm"], default="ddim")
    ap.add_argument("--steps", type=int, default=20, help="DDIM steps (ignored for ddpm)")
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
    s = config["Stats"][a.dataset]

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
        adapter_state = adapter["lora_ema"]
        loaded = dit.load_state_dict(adapter_state, strict=False)
        if loaded.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in LoRA adapter: {loaded.unexpected_keys}")
        if not adapter_state:
            raise RuntimeError("LoRA adapter checkpoint contains no adapter weights")
    else:
        dit.load_state_dict(base_state, strict=True)
    dit.eval()

    # Geometry mask and boundary classes come from a real sample; its Re is ignored.
    folder = config["Datasets"][a.dataset]["folder"]
    ds = dataset_csv(
        folder=f"{ROOT}/Data/Problems/{folder}",
        meta=a.dataset,
        include_boundary_type=True,
    )
    np.random.seed(a.seed)                                         # fixes the random shift
    _, _, mask, wall, _, boundary_type = ds[a.geom_idx]
    mask_px = torch.as_tensor(mask).float().unsqueeze(0).to(device)          # (1,H,W)
    class_ids = torch.as_tensor(boundary_type).long().to(device)
    cond = torch.nn.functional.one_hot(class_ids, num_classes=5)[..., 1:]
    cond = cond.permute(2, 0, 1).unsqueeze(0).float()                        # (1,4,H,W)

    log_re = float(np.log10(a.re) - 2.5)                           # same transform as training
    img = sample(dit, vae, scheduler, a.solver, a.steps, log_re, ds_id,
                 cond, mask_px, device, a.seed)[0].cpu().numpy()

    u = from_unit_range(img[0], s["U_CLIP_MIN"], s["U_CLIP_MAX"])
    v = from_unit_range(img[1], s["V_CLIP_MIN"], s["V_CLIP_MAX"])
    p = from_unit_range(img[2], s["P_CLIP_MIN"], s["P_CLIP_MAX"])
    domain = mask_px[0].cpu().numpy().astype(bool)

    div, mom, div_med, mom_med = residuals(u, v, p, a.re, domain)
    hide = lambda x: np.where(domain, x, np.nan)

    panels = [(u, "u (m/s)", "jet"), (v, "v (m/s)", "jet"), (p, "p (Pa)", "jet"),
              (div, f"divergence\nmedian |div| = {div_med:.4f}", "seismic"),
              (mom, f"momentum residual\nmedian = {mom_med:.4f}", "seismic")]

    x = np.linspace(0, 1, 256)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5))
    for ax, (arr, title, cmap) in zip(axes, panels):
        c = ax.contourf(x, x, hide(arr), levels=100, cmap=cmap)
        fig.colorbar(c, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_aspect("equal")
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
