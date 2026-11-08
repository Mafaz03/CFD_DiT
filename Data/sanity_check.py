# test_multi.py
from torch.utils.data import DataLoader
from multi_cfd import build_dataset, build_sampler, make_stats_tensor
from dataset_cfd import config


def main():
    names = list(config["Datasets"].keys())
    dataset, parts = build_dataset(names)
    print({n: len(p) for n, p in zip(names, parts)})

    loader = DataLoader(dataset, batch_size=8, sampler=build_sampler(parts), num_workers=2)
    images, re_n, mask, wall, uv, boundary_type, ds_id = next(iter(loader))
    print(images.shape, re_n, boundary_type.shape, ds_id)
    print(make_stats_tensor(names, "cpu").shape)


if __name__ == "__main__":
    main()
