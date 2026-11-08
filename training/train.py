import json, torch
from pathlib import Path
from torch.utils.data import DataLoader

from VAE import VAE
from DiT_model import *
from DDPM import *
from DDPM import LinearNoiseScheduler
from training import train_dit
from Data.multi_cfd import build_split, make_stats_tensor

ROOT = Path(__file__).resolve().parent
config = json.load(open(f"{ROOT}/config/config.json"))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = list(config["Datasets"].keys())

    scheduler = LinearNoiseScheduler(config["Scheduler"]["num_timesteps"],
                                     config["Scheduler"]["beta_start"],
                                     config["Scheduler"]["beta_end"])

    vae = VAE(device=device, freeze=True, scaling_factor=config["VAE"]["scaling_factor"],
              path=f"{ROOT}/pretrained/sd-vae-ft-mse")
    vae.load_state_dict(torch.load(f"{ROOT}/{config['saves']['VAE_Path']}", map_location=device))
    vae = vae.to(device)

    d = config["DiT"]
    dit = DiT(d_model=d["d_model"], patch_size=d["patch_size"], grid_size=d["grid_size"],
              g_channels=d["g_channels"], timestep_emb_dim=d["timestep_emb_dim"],
              number_emb_dim=d["number_emb_dim"], num_layers=d["num_layers"],
              num_heads=d["num_heads"], num_datasets=len(names),
              use_ckpt=bool(config["Training"]["grad_checkpoint"])).to(device)
    print(f"DiT params: {sum(p.numel() for p in dit.parameters()):,}")

    train_ds, test_ds, sampler = build_split(names, train_frac=0.7, seed=0, alpha=0.5)
    bs = config["Training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=4, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=bs, shuffle=False,   num_workers=2)

    stats = make_stats_tensor(names, device)
    train_dit(config["Training"]["epochs"], train_loader, test_loader,
              dit, vae, scheduler, device, stats)


if __name__ == "__main__":
    main()