"""Fine-tune a CFD DiT checkpoint with attention LoRA adapters."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Data.multi_cfd import build_split, make_stats_tensor
from DDPM import LinearNoiseScheduler
from DiT_model.DiT import DiT
from VAE import VAE
from training.training import train_dit


ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "config" / "config.json").open() as stream:
    config = json.load(stream)


def load_foundation(dit: DiT, checkpoint_path: Path, dataset_order: list[str]) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Foundation DiT checkpoint not found: {checkpoint_path}. "
            "Set --foundation to the trained DiT checkpoint before submitting the job."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    if not isinstance(state, dict):
        raise TypeError(f"No model state dictionary found in {checkpoint_path}")

    saved_order = checkpoint.get("dataset_order")
    if saved_order is not None and list(saved_order) != dataset_order:
        raise ValueError(
            "Dataset ID order in the foundation checkpoint differs from config.json. "
            f"Checkpoint={saved_order}, config={dataset_order}"
        )
    if saved_order is None:
        print("Warning: foundation checkpoint has no dataset_order metadata; "
              "assuming config.json preserves its original dataset ID order.", flush=True)

    expected_embedding = dit.ds_embed.weight.shape
    found_embedding = state.get("ds_embed.weight")
    if found_embedding is None or tuple(found_embedding.shape) != tuple(expected_embedding):
        raise ValueError(
            "Foundation dataset embedding shape does not match the configured datasets: "
            f"checkpoint={None if found_embedding is None else tuple(found_embedding.shape)}, "
            f"model={tuple(expected_embedding)}. Keep the foundation dataset list/order unchanged "
            "for this fine-tuning script."
        )

    missing, unexpected = dit.load_state_dict(state, strict=False)
    invalid_missing = [name for name in missing if "_lora_" not in name]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"Foundation checkpoint mismatch. Missing non-LoRA keys={invalid_missing}; "
            f"unexpected keys={unexpected}"
        )
    print(f"Loaded foundation weights from {checkpoint_path}; "
          f"initialized {len(missing)} LoRA tensors.", flush=True)


def main() -> None:
    lora_cfg = config["LoRA"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=config["Data"]["meta"],
                        choices=list(config["Datasets"]),
                        help="Configured target dataset to fine-tune on")
    parser.add_argument("--foundation", default=config["saves"]["DiT_Path"],
                        help="Foundation DiT checkpoint (EMA weights are preferred)")
    parser.add_argument("--output", default=None, help="LoRA adapter checkpoint output path")
    parser.add_argument("--epochs", type=int, default=lora_cfg["epochs"])
    parser.add_argument("--learning-rate", type=float, default=lora_cfg["learning_rate"])
    parser.add_argument("--warmup-steps", type=int, default=lora_cfg["warmup_steps"])
    parser.add_argument("--rank", type=int, default=lora_cfg["rank"])
    parser.add_argument("--alpha", type=float, default=lora_cfg["alpha"])
    parser.add_argument("--dropout", type=float, default=lora_cfg["dropout"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None, help="LoRA adapter checkpoint to continue from")

    args = parser.parse_args()

    if args.rank < 1 or args.epochs < 1 or args.learning_rate <= 0:
        parser.error("rank, epochs, and learning rate must be positive")
    if args.alpha <= 0 or not 0 <= args.dropout < 1:
        parser.error("alpha must be positive and dropout must be in [0, 1)")
    if args.warmup_steps < 0:
        parser.error("warmup-steps cannot be negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    names = list(config["Datasets"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    foundation_path = Path(args.foundation)
    if not foundation_path.is_absolute():
        foundation_path = ROOT / foundation_path
    output_path = Path(args.output) if args.output else Path("models") / f"DiT_LoRA_{args.dataset}.pth"
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    vae = VAE(
        device=device,
        freeze=True,
        scaling_factor=config["VAE"]["scaling_factor"],
        path=str(ROOT / "pretrained" / "sd-vae-ft-mse"),
    )
    vae.load_state_dict(torch.load(ROOT / config["saves"]["VAE_Path"], map_location=device))
    vae = vae.to(device).eval()

    d = config["DiT"]
    dit = DiT(
        d_model=d["d_model"], patch_size=d["patch_size"], grid_size=d["grid_size"],
        g_channels=d["g_channels"], timestep_emb_dim=d["timestep_emb_dim"],
        number_emb_dim=d["number_emb_dim"], num_layers=d["num_layers"],
        num_heads=d["num_heads"], num_datasets=len(names),
        use_ckpt=bool(config["Training"]["grad_checkpoint"]),
        lora_rank=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
    ).to(device)
    load_foundation(dit, foundation_path, names)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        if ckpt.get("format") != "cfd_dit_lora_v1":
            raise ValueError("Not a LoRA adapter checkpoint")
        if ckpt["rank"] != args.rank or ckpt["alpha"] != args.alpha:
            raise ValueError(f"Rank/alpha mismatch: ckpt={ckpt['rank']}/{ckpt['alpha']}, args={args.rank}/{args.alpha}")

        if "lora" in ckpt:
            adapter, source = ckpt["lora"], "lora (live)"
        elif "lora_ema" in ckpt:
            adapter, source = ckpt["lora_ema"], "lora_ema (no live weights in this file)"
        else:
            raise KeyError(f"No adapter weights in {args.resume}; keys={list(ckpt.keys())}")

        res = dit.load_state_dict(adapter, strict=False)
        expected = sum("_lora_" in n for n, _ in dit.named_parameters())
        assert not res.unexpected_keys, res.unexpected_keys
        assert len(adapter) == expected, (len(adapter), expected)
        print(f"Resumed adapter from {args.resume} using {source} (epoch {ckpt['epoch']})", flush=True)

    # Keep the foundation, dataset embeddings, VAE, and boundary encoder fixed.
    # Only the QKV/projection LoRA A/B factors are trained.
    for name, parameter in dit.named_parameters():
        parameter.requires_grad_("_lora_" in name)
    trainable_count = sum(p.numel() for p in dit.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in dit.parameters())
    print(f"Trainable parameters: {trainable_count:,}/{total_count:,}", flush=True)

    train_ds, test_ds, sampler = build_split(
        [args.dataset], train_frac=0.7, seed=args.seed, alpha=0.5,
        dataset_id_map={args.dataset: names.index(args.dataset)},
    )
    batch_size = config["Training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=4, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    if len(train_loader) == 0:
        raise ValueError("The selected dataset is too small for the configured batch size")
    if len(test_loader) == 0:
        raise ValueError("The selected dataset has no test samples; adjust the split or add data")

    scheduler = LinearNoiseScheduler(
        config["Scheduler"]["num_timesteps"],
        config["Scheduler"]["beta_start"],
        config["Scheduler"]["beta_end"],
    )
    stats = make_stats_tensor(names, device)
    metadata = {
        "base_checkpoint": str(foundation_path),
        "dataset_order": names,
        "target_dataset": args.dataset,
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "seed": args.seed,
    }
    print(f"Fine-tuning {args.dataset} from {foundation_path}; saving adapter to {output_path}",
          flush=True)
    train_dit(
        args.epochs, train_loader, test_loader, dit, vae, scheduler, device, stats,
        learning_rate=args.learning_rate, warmup_steps=args.warmup_steps,
        save_path=str(output_path), adapter_metadata=metadata,
    )


if __name__ == "__main__":
    main()
