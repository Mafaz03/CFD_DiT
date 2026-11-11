# CFD DiT Studio

This is a local browser interface for drawing a 2D fluid domain, painting boundary labels, selecting a foundation checkpoint and optional LoRA adapter, and viewing predicted u, v, and p fields.

## Run

From the repository root, in the same Python environment used for inference:

```bash
python interface/app.py
```

Open `http://127.0.0.1:8765`. The server binds to localhost by default. To use another port, pass `--port 8766`. Put foundation checkpoints and LoRA adapters under `models/`; the picker detects names containing `lora` or `adapter` as adapters. The configured VAE checkpoint must also exist at the path in `config/config.json`.

## Input conventions

- Geometry is rasterized on the same 256 by 256 normalized grid as `Data/dataset_creation.py`, with coordinates from 0 to 1. Nested polygon outlines toggle fluid and solid regions using the same even/odd rule as its boundary-loop rasterizer. Rectangles can then be applied in order using union (add fluid cells) or intersection (keep only overlap).
- The mask edge is `mask & ~binary_erosion(mask)`, matching `Data/dataset_cfd.py` and `training.training.latent_mask_from_pixel` conventions.
- Boundary classes are 1 no-slip, 2 inlet, 3 outlet, and 4 moving wall. They are converted to four one-hot maps in class order, with class 0 as background. Any edge pixels between painted strokes inherit the nearest painted edge class, matching the label transfer used during dataset creation.
- The chosen physics dataset supplies the trained dataset ID and the U/V/P clip ranges used to convert model outputs to physical fields. Reynolds conditioning uses `log10(Re) - 2.5`, as in training and inference.
- The pixel mask is downsampled to the 32 by 32 latent grid with max pooling by 8, and the same scheduler and VAE decode path as `inference/infer.py` are used.

The editor creates model inputs in the same tensor format as training. A hand-drawn domain still may be unlike the geometries in the training set, so a valid prediction is not a guarantee of physical accuracy.

## Model architecture presets

`DiT.state_dict()` does not record the number of attention heads, so select the correct preset for the checkpoint. Presets are in `interface/model_presets.json`. The interface verifies the checkpoint's embedding width and number of transformer layers against the selected preset before loading it. Keep these values accurate for the models in `models/`; update the preset JSON when a checkpoint was trained with different settings. The XL preset reflects the repository's current config (`d_model=1152`, 28 layers, 16 heads); Base follows the recommended 768 / 12 / 12 setup.

The interface rejects foundation checkpoints whose dataset embedding count or saved dataset order conflicts with the current config. This keeps dataset IDs aligned with the trained model.

Predictions are saved as downloadable compressed NumPy archives containing the 256 by 256 coordinates, mask, boundary labels, and u/v/p arrays.
