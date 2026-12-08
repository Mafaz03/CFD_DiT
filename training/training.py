import torch
from torch.optim import AdamW
import torch.nn.functional as F

import json
from pathlib import Path

from torch.optim.lr_scheduler import CosineAnnealingLR

import math
from copy import deepcopy
from torch.optim.lr_scheduler import LambdaLR


ROOT = Path(__file__).resolve().parent.parent
with open(f"{ROOT}/config/config.json", "r") as file:
    config = json.load(file)


def to_unit_range(x, clip_min, clip_max):
    return 2.0 * (x - clip_min) / (clip_max - clip_min) - 1.0

def from_unit_range(x, clip_min, clip_max):
    return (x + 1.0) / 2.0 * (clip_max - clip_min) + clip_min


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def latent_mask_from_pixel(mask_px, latent_hw):
    """'Any pixel inside' -> latent cell inside. mask_px (B,H,W) -> (B,1,h,w).
    Use this SAME function in training and inference (samplers too)."""
    f = mask_px.shape[-1] // latent_hw[-1]
    return F.max_pool2d(mask_px.unsqueeze(1).float(), f)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def masked_mean_std(tgt, m, min_std=0.05):
    """Per-sample, per-channel mean / std of tgt inside mask m. tgt (b,C,H,W), m (b,1,H,W)."""
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    mean = (tgt * m).sum((2, 3), keepdim=True) / n
    std = (((tgt - mean) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt().clamp_min(min_std)
    return mean, std, n


def eps_loss_fn(pred, noise, mask_lat):
    """Masked MSE on the predicted noise (latent space), normalised per sample so every
    sample counts once regardless of domain size. Scalar."""
    denom = mask_lat.sum((1, 2, 3)).clamp_min(1) * pred.shape[1]
    return ((pred - noise).pow(2).sum((1, 2, 3)) / denom).mean()


def outside_loss_fn(d, mask):
    """Decoded value should be 0 (normalised units) outside the domain. Returns (b,)."""
    out = (1 - mask).unsqueeze(1).float()
    return (d.pow(2) * out).sum((1, 2, 3)) / (out.sum((1, 2, 3)) * d.shape[1]).clamp_min(1)


# def gradient_loss_fn(d, tgt, mask):
#     """L1 error of finite-difference gradients vs ground truth, std-normalised, inside the domain. Returns (b,)."""
#     # m = mask.unsqueeze(1).float()
#     # mx = m[..., 1:] * m[..., :-1]
#     # my = m[:, :, 1:, :] * m[:, :, :-1, :]

#     # _, std, _ = masked_mean_std(tgt, m)
#     # std = std.detach()

#     # gx = ((d[..., 1:] - d[..., :-1]) - (tgt[..., 1:] - tgt[..., :-1])).abs() / std
#     # gy = ((d[:, :, 1:] - d[:, :, :-1]) - (tgt[:, :, 1:] - tgt[:, :, :-1])).abs() / std
#     # C = tgt.shape[1]
#     # return ((gx * mx).sum((1, 2, 3)) / (mx.sum((1, 2, 3)).clamp_min(1) * C)
#     #         + (gy * my).sum((1, 2, 3)) / (my.sum((1, 2, 3)).clamp_min(1) * C))

#     return 0


# def corr_loss_fn(d, tgt, mask):
#     """1 - Pearson correlation inside the domain, per channel, averaged over channels. Returns (b,)."""
#     # m = mask.unsqueeze(1).float()
#     # d_mean, _, _ = masked_mean_std(d, m)
#     # t_mean, _, _ = masked_mean_std(tgt, m)
#     # dc = (d - d_mean) * m
#     # yc = (tgt - t_mean) * m
#     # corr = 1 - (dc * yc).sum((2, 3)) / ((dc.pow(2).sum((2, 3)) + 1e-8).sqrt() * (yc.pow(2).sum((2, 3)) + 1e-8).sqrt())
#     # return corr.mean(1)

#     return 0

def wall_loss_fn(d, wall, ds_id, stats):
    """No-slip: decoded u, v should sit at the normalised position of 0 m/s on wall pixels.
    Error is measured as a fraction of each component's half clip range, so all datasets share one scale.
    d (b,3,H,W) decoded in [-1, 1], wall (b,H,W). Returns (b,)."""
    lo = stats[ds_id][:, :2, 0].view(-1, 2, 1, 1)
    hi = stats[ds_id][:, :2, 1].view(-1, 2, 1, 1)
    zero = -(hi + lo) / (hi - lo).clamp_min(1e-6)        # where 0 m/s sits in [-1, 1]
    err = (d[:, :2].float() - zero) ** 2                 # = (u / half_range)^2
    wall = wall.unsqueeze(1).float()
    return (err.sum(1, keepdim=True) * wall).sum((1, 2, 3)) / wall.sum((1, 2, 3)).clamp_min(1)

def decode_losses(x0_pred, vae, wall, mask, tgt, ds_id, stats):
    d = vae.decode(x0_pred).float()
    return (wall_loss_fn(d, wall, ds_id, stats),
            outside_loss_fn(d, mask),
            # gradient_loss_fn(d, tgt, mask),
            # corr_loss_fn(d, tgt, mask)
            )

# ---------------------------------------------------------------------------
# Inference helper: guaranteed exact outside region
# ---------------------------------------------------------------------------

@torch.no_grad()
def decode_to_fields(vae, z0, mask_px, meta):
    """Decode a latent into u, v, and pressure targets, with NaN outside the domain.
    z0 (1,C,h,w); mask_px (H,W) or (1,H,W). Pressure remains in the dataset's
    legacy Pa representation."""
    s = config["Stats"][meta]
    d = vae.decode(z0)                                         # (1,3,H,W), normalised
    m = mask_px.reshape(1, 1, *mask_px.shape[-2:]).bool().to(d.device)

    u = from_unit_range(d[:, 0:1], s["U_CLIP_MIN"], s["U_CLIP_MAX"])
    v = from_unit_range(d[:, 1:2], s["V_CLIP_MIN"], s["V_CLIP_MAX"])
    p = from_unit_range(d[:, 2:3], s["P_CLIP_MIN"], s["P_CLIP_MAX"])

    nan = torch.tensor(float("nan"), device=d.device)
    return tuple(torch.where(m, a, nan) for a in (u, v, p))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prepare_batch(images, numbers, mask, wall, boundary_type, ds_id, vae, scheduler, device):
    images  = images.to(device)
    numbers = numbers.float().to(device)
    ds_id   = ds_id.long().to(device)

    with torch.no_grad():
        mu, logvar = vae.encode(images)
        z = vae.reparameterize(mu, logvar)

    mask_px = mask.to(device).float()
    class_ids = boundary_type.to(device).long()
    # Classes 1–4 become separate channels; background class 0 is all zeros.
    cond = F.one_hot(class_ids, num_classes=5)[..., 1:].permute(0, 3, 1, 2).float()

    boundary_mask = latent_mask_from_pixel(mask_px, z.shape[-2:])

    z = z * boundary_mask

    noise = torch.randn_like(z) * boundary_mask
    t = torch.randint(0, scheduler.num_timesteps, (z.shape[0],), device=device)
    noisy_im = scheduler.add_noise(z, noise, t)
    return images, numbers, z, cond, mask_px, boundary_mask, noise, t, noisy_im, ds_id


@torch.no_grad()
def evaluate_eps(test_loader, dit, vae, scheduler, device):
    dit.eval()
    total = 0.0
    for images, numbers, mask, wall, _, boundary_type, ds_id in test_loader:
        _, numbers, z, cond, mask_px, boundary_mask, noise, t, noisy_im, ds_id = prepare_batch(
            images, numbers, mask, wall, boundary_type, ds_id, vae, scheduler, device)
        pred = dit(noisy_im, t, numbers, cond, ds_id) * boundary_mask
        total += eps_loss_fn(pred, noise, boundary_mask).item()
    return total / len(test_loader)


@torch.no_grad()
def evaluate_outside(test_loader, dit, vae, scheduler, device, t_eval=100):
    dit.eval()
    total, n = 0.0, 0
    for images, numbers, mask, wall, _, boundary_type, ds_id in test_loader:
        _, numbers, z, cond, mask_px, boundary_mask, noise, _, _, ds_id = prepare_batch(
            images, numbers, mask, wall, boundary_type, ds_id, vae, scheduler, device)
        t = torch.full((z.shape[0],), t_eval, device=device, dtype=torch.long)
        noisy = scheduler.add_noise(z, noise, t)
        pred = dit(noisy, t, numbers, cond, ds_id) * boundary_mask
        x0 = scheduler.get_x0(noisy, pred, t, clamp_range=(-4, 4))
        d = vae.decode(x0)
        total += outside_loss_fn(d, mask_px).sqrt().mean().item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def check_empty_latent(vae, z_channels, latent_hw, device):
    """If this is far from 0, the frozen VAE decoder is the limit; fine-tune it with an outside loss."""
    d0 = vae.decode(torch.zeros(1, z_channels, *latent_hw, device=device))
    print(f"[VAE] decode(zeros): mean|d|={d0.abs().mean().item():.4f} "
          f"min={d0.min().item():.4f} max={d0.max().item():.4f}", flush=True)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_dit(epochs, train_loader, test_loader, dit, vae, scheduler, device, stats,
              start_epoch=0, learning_rate=None, warmup_steps=None,
              save_path=None, adapter_metadata=None):
    

    T = config["Training"]
    acc = T["accumulation_step"]
    lam_bc, lam_gr = T.get("bc_lambda", 1.0), T.get("gr_lambda", 1.0)
    lam_corr, lam_out = T.get("corr_lambda", 0.1), T.get("out_lambda", 10.0)
    n_dec = T.get("n_decode", 4)
    use_bf16 = bool(T.get("bf16", 0)) and device == "cuda"

    vae.eval().requires_grad_(False)
    ema = deepcopy(dit).eval().requires_grad_(False)

    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable DiT parameters were found")
    lr = T["learning_rate"] if learning_rate is None else learning_rate
    opt = AdamW(trainable_params, lr=lr, weight_decay=0)
    steps_per_epoch = math.ceil(len(train_loader) / acc)
    total_steps = max(1, epochs * steps_per_epoch)
    warm = T["warmup_steps"] if warmup_steps is None else warmup_steps
    warm = max(1, int(warm))
    lr_fn = lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    sched = LambdaLR(opt, lr_fn)

    print(f"steps/epoch={math.ceil(len(train_loader)/acc)}  total_steps={total_steps}  warmup={warm}")

    step_count = 0
    @torch.no_grad()
    def ema_update():
        nonlocal step_count
        step_count += 1
        d = min(T["ema_decay"], (1 + step_count) / (10 + step_count))
        for pe, p in zip(ema.parameters(), dit.parameters()):
            pe.lerp_(p, 1 - d)

    losses, test_losses = [], []
    for epoch in range(start_epoch, epochs):
        dit.train()
        sums = dict(eps=0., bc=0., out=0., gr=0., cr=0., tot=0.)
        step = 0
        opt.zero_grad()
        for images, numbers, mask, wall, _, boundary_type, ds_id in train_loader:
            step += 1
            images, numbers, z, cond, mask_px, bmask, noise, t, noisy, ds_id = prepare_batch(
                images, numbers, mask, wall, boundary_type, ds_id, vae, scheduler, device)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = dit(noisy, t, numbers, cond, ds_id)
            pred = pred.float() * bmask

            eps_loss = eps_loss_fn(pred, noise, bmask)

            # pixel losses on a small random subset of low-noise samples
            ab = scheduler.alpha_cum_prod.to(device)[t]
            idx = (t < 500).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), device=device)[:n_dec]]
            zero = torch.zeros((), device=device)
            bc = out = gr = cr = zero
            if len(idx) > 0:
                x0 = scheduler.get_x0(noisy[idx], pred[idx], t[idx], clamp_range=(-4, 4))
                w_e, o_e = decode_losses(x0, vae, wall.to(device)[idx], mask_px[idx],
                                                   images[idx], ds_id[idx], stats)
                w = ab[idx]; B = z.shape[0]
                bc  = lam_bc   * (w * w_e).sum() / B
                out = lam_out  * (w * o_e).sum() / B
                # gr  = lam_gr   * (w * g_e).sum() / B
                # cr  = lam_corr * (w * c_e).sum() / B

            total = eps_loss + bc + out #+ gr + cr
            (total / acc).backward()

            # Flush a short final accumulation window so every batch contributes.
            window_size = min(acc, len(train_loader) - ((step - 1) // acc) * acc)
            if step % acc == 0 or step == len(train_loader):
                if window_size < acc:
                    # Losses were divided by `acc`; rescale the partial window
                    # to the same average gradient as a full accumulation step.
                    for parameter in trainable_params:
                        if parameter.grad is not None:
                            parameter.grad.mul_(acc / window_size)
                torch.nn.utils.clip_grad_norm_(trainable_params, T["grad_clip"])
                opt.step(); sched.step(); opt.zero_grad(); ema_update()

            for k, v in zip(sums, (eps_loss, bc, out, gr, cr, total)):
                sums[k] += v.item()

        n = len(train_loader)
        losses.append(sums["tot"] / n)
        te = evaluate_eps(test_loader, ema, vae, scheduler, device)
        to = evaluate_outside(test_loader, ema, vae, scheduler, device)
        test_losses.append(te)
        print(f"[DiT] epoch={epoch+1} total={sums['tot']/n:.5f} | eps={sums['eps']/n:.5f} "
              f"bc={sums['bc']/n:.5f} out={sums['out']/n:.5f} gr={sums['gr']/n:.5f} "
              f"corr={sums['cr']/n:.5f} | test_eps(ema)={te:.5f} test_outside={to:.5f} "
              f"lr={sched.get_last_lr()[0]:.2e}", flush=True)

        if (epoch + 1) % config["saves"]["DiT_Save_every"] == 0 or epoch + 1 == epochs:
            destination = save_path or config["saves"]["DiT_Path"]
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
            if adapter_metadata is not None:
                ema_state = ema.state_dict()
                adapter_state = {
                    key: value.detach().cpu()
                    for key, value in ema_state.items()
                    if "_lora_" in key
                }
                # Save the live adapter too. The foundation training EMA decay is
                # tuned for long full-model runs and can heavily shrink a short
                # LoRA fine-tune, especially the B factors initialized at zero.
                live_adapter_state = {
                    key: value.detach().cpu()
                    for key, value in dit.state_dict().items()
                    if "_lora_" in key
                }
                if not adapter_state:
                    raise RuntimeError("LoRA checkpoint requested, but no LoRA parameters were found")
                live_b_norm = sum(
                    value.float().square().sum() for key, value in live_adapter_state.items()
                    if key.endswith("_lora_B")
                ).sqrt().item()
                ema_b_norm = sum(
                    value.float().square().sum() for key, value in adapter_state.items()
                    if key.endswith("_lora_B")
                ).sqrt().item()
                print(f"[LoRA] saved live B norm={live_b_norm:.6g}; EMA B norm={ema_b_norm:.6g}",
                      flush=True)
                payload = {
                    **adapter_metadata,
                    "format": "cfd_dit_lora_v1",
                    "lora_ema": adapter_state,
                    "lora": live_adapter_state,
                    "epoch": epoch + 1,
                }
            else:
                payload = {"model": dit.state_dict(), "ema": ema.state_dict(),
                           "opt": opt.state_dict(), "epoch": epoch + 1}
            torch.save(payload, destination)
    return losses, test_losses
