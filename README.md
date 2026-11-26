# CFD DiT

CFD DiT is a research codebase for generating two dimensional incompressible flow fields with a boundary conditioned diffusion transformer. A VAE encodes the velocity and pressure fields; a DiT denoiser is conditioned on geometry, boundary labels, Reynolds number, and dataset identity. The repository includes data preparation, model training, sampling, visualization, and a browser based inference interface.

## Repository map

- `Data/` — CSV processing, geometry masks, boundary labels, statistics, and dataset loaders.
- `VAE/`, `DiT_model/`, `DDPM/` — model and diffusion scheduler implementations.
- `training/` — base DiT, LoRA, and VAE training entry points and PBS job scripts.
- `inference/` — command line sampling and example notebooks/results.
- `interface/` — local browser app for drawing a domain and requesting predictions; see [interface/README.md](interface/README.md).
- `config/config.json` — model, scheduler, dataset, training, and normalization settings.
- `docs/`, `images/`, `renderings/` — architecture notes, plots, and rendering utilities.

## Requirements and assets

Use Python with PyTorch and the scientific Python packages used by the scripts, including NumPy, pandas, SciPy, Matplotlib, Pillow, and tqdm. Install a PyTorch build suitable for your CPU or CUDA environment. The repository does not currently include a pinned dependency file.

Training and inference also require assets that are not included here:

- The processed CFD datasets under `Data/Problems/`, arranged in folders named by `config/config.json` (for example, `Wall_Barrier_domain/`).
- A pretrained Stable Diffusion VAE directory at `pretrained/sd-vae-ft-mse/`.
- Model checkpoints under `models/`, including the VAE checkpoint configured by `saves.VAE_Path` and a DiT checkpoint for inference. Update the paths in `config/config.json` as needed.

Dataset CSVs and checkpoints can be large; keep them out of version control where appropriate. Training scripts select CUDA when available and otherwise run on CPU, though training is intended for GPU systems.

## Inference

From the repository root, sample a configured dataset case by Reynolds number:

```bash
python inference/infer.py --dataset Backward_Facing_Step --solver ddim --steps 20 --re 134
```

The script writes a flow visualization under `results/` by default. Other supported solvers are `ddpm` and `heun`; see `python inference/infer.py --help` for all options. To use a LoRA adapter, pass `--lora-adapter PATH` and, if needed, `--foundation PATH`.

## Browser interface

Start the local interface from the repository root:

```bash
python interface/app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The interface needs the VAE and DiT checkpoints, and dataset CSVs for its dataset-backed controls. See [interface/README.md](interface/README.md) for geometry, boundary-label, checkpoint-preset, and output details.

## Training

Configure datasets, model dimensions, paths, and training parameters in `config/config.json`, then run from the repository root:

```bash
python training/train.py
```

For adapter training, use `python training/train_lora.py --help` to inspect the available arguments. VAE training code is in `training/train_vae/`. The `.pbs` files provide cluster job templates; review their resource requests and paths before submitting them to a scheduler.

## Data preparation

Data utilities in `Data/` convert source CFD files into gridded CSVs, masks, labels, and statistics. Their arguments and expected formats vary by source; use each script's `--help` or top-level documentation before running. Ensure the dataset folder names and metadata entries match `config/config.json`.

## Notes

This is research software. Generated fields are model predictions and should be checked against the intended geometry, boundary conditions, and physical constraints before being used in engineering decisions. Reproducibility depends on matching the checkpoint architecture and dataset ordering to the configuration used during training.
