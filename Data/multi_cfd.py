import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset, WeightedRandomSampler, Subset
from Data.dataset_cfd import dataset_csv, config, ROOT
from torch.utils.data import random_split


class OneCFD(Dataset):
    """One problem (e.g. Lid_Driven). Adds a dataset id and a global Re value."""

    def __init__(self, name, ds_id, orientation_augmentation=None):
        self.ds_id = ds_id
        self.meta = config["Datasets"][name].get("meta", name)
        self.stats = config["Stats"][self.meta]
        self.weight = config["Datasets"][name].get("weight", 1.0)

        folder = config["Datasets"][name]["folder"]
        self.data = dataset_csv(
            folder=f"{ROOT}/Data/Problems/{folder}",
            meta=self.meta,
            include_boundary_type=True,
            orientation_augmentation=orientation_augmentation,
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        uvp, re_z, mask, wall, uv, boundary_type = self.data[i]

        # undo this dataset's z-score to get the real Reynolds number
        re = re_z * self.stats["Re_Std"] + self.stats["Re_Mean"]

        # one shared scale for all datasets
        re_n = np.float32(np.log10(re) - 2.5)

        return uvp, re_n, mask, wall, uv, boundary_type, self.ds_id


def build_dataset(names):
    parts = [OneCFD(name, k) for k, name in enumerate(names)]
    return ConcatDataset(parts), parts


def build_sampler(parts, alpha=0.5):
    """alpha=0: natural frequency. alpha=1: every dataset drawn equally often."""
    weights = []
    for p in parts:
        weights += [p.weight / len(p) ** alpha] * len(p)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_stats_tensor(names, device):
    """Shape (num_datasets, 3, 2): [dataset][u, v, p][min, max]"""
    rows = []
    for n in names:
        meta = config["Datasets"][n].get("meta", n)
        s = config["Stats"][meta]
        rows.append([[s[f"{c}_CLIP_MIN"], s[f"{c}_CLIP_MAX"]] for c in "UVP"])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def build_split(names, train_frac=0.7, seed=0, alpha=0.5, dataset_id_map=None):
    dataset_id_map = dataset_id_map or {name: i for i, name in enumerate(names)}
    g = torch.Generator().manual_seed(seed)
    tr, te, w = [], [], []
    for name in names:
        ds_id = dataset_id_map[name]
        base = OneCFD(name, ds_id)
        n_train = int(train_frac * len(base))
        train_indices, test_indices = random_split(
            range(len(base)), [n_train, len(base) - n_train], generator=g
        )
        # Keep training samples in their original orientation. Pass an
        # augmentation mode explicitly here only when orientation transforms
        # (rotations/mirrors) are intentionally enabled.
        
        dataset_keys = {name.casefold(), base.meta.casefold()}
        if dataset_keys & {"lid_driven_flow", "lid_driven"}:
            augmentation = "lid_driven"  # +90°, −90°, or unchanged
        else:
            augmentation = "rotate_flip"  # +90°, −90°, mirror, or unchanged

        augmentation = None

        train_part = OneCFD(name, ds_id, orientation_augmentation=augmentation)
        tr.append(Subset(train_part, train_indices.indices))
        te.append(Subset(base, test_indices.indices))
        w += [base.weight / max(n_train, 1) ** alpha] * n_train
    sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    return ConcatDataset(tr), ConcatDataset(te), sampler
