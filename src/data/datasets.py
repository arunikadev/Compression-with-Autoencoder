import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import CIFAR100

from src.data.augment import build_eval_transform, build_train_transform
from src.data.splits import load_split_file
from src.utils.seed import get_worker_init_fn

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


class ImageNet100ShardedDataset(Dataset):
    """Unified loader for Kaggle `ambityga/imagenet100` (train.X1..train.X4 + val.X + Labels.json).

    Always maps synset directory names to a deterministic global index `0..C-1`
    derived from sorted synset keys in `Labels.json` (or `selected_synsets`),
    preventing the per-shard label reset bug of naive ImageFolder concatenation.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        selected_synsets: Optional[Sequence[str]] = None,
        indices: Optional[Sequence[int]] = None,
        return_index: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.return_index = return_index

        labels_path = self.root / "Labels.json"
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels.json not found at {labels_path}")

        with open(labels_path, "r", encoding="utf-8") as f:
            raw_labels: Dict[str, str] = json.load(f)

        all_synsets = sorted(raw_labels.keys())
        if selected_synsets is not None:
            missing = set(selected_synsets) - set(all_synsets)
            if missing:
                raise ValueError(f"Unknown synsets not in Labels.json: {sorted(missing)[:5]}")
            self.classes = sorted(selected_synsets)
        else:
            self.classes = all_synsets

        self.synset_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.classes)}
        self.class_names: Dict[str, str] = {s: raw_labels[s] for s in self.classes}

        if split == "train":
            shard_dirs = sorted(p for p in self.root.glob("train.X*") if p.is_dir())
            if not shard_dirs:
                fallback = self.root / "train"
                if fallback.is_dir():
                    shard_dirs = [fallback]
                else:
                    raise FileNotFoundError(
                        f"Neither train.X* shards nor train/ directory found under {self.root}"
                    )
        elif split in ("test", "val"):
            val_x = self.root / "val.X"
            val_plain = self.root / "val"
            if val_x.is_dir():
                shard_dirs = [val_x]
            elif val_plain.is_dir():
                shard_dirs = [val_plain]
            else:
                raise FileNotFoundError(
                    f"Neither val.X/ nor val/ directory found under {self.root}"
                )
        else:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train' or 'test'/'val'.")

        all_samples: List[Tuple[str, int, str]] = []
        for shard_dir in shard_dirs:
            for class_dir in sorted(p for p in shard_dir.iterdir() if p.is_dir()):
                synset = class_dir.name
                if synset not in self.synset_to_idx:
                    continue
                label = self.synset_to_idx[synset]
                for img_path in sorted(class_dir.iterdir()):
                    if _is_image_file(img_path):
                        rel_key = f"{synset}/{img_path.name}"
                        all_samples.append((str(img_path), label, rel_key))

        # Sort deterministically independent of OS / shard directory order
        all_samples.sort(key=lambda item: (item[1], item[2]))
        base_samples: List[Tuple[str, int]] = [(p, y) for p, y, _ in all_samples]

        if indices is not None:
            self.samples = [base_samples[i] for i in indices]
            self.orig_indices = list(indices)
        else:
            self.samples = base_samples
            self.orig_indices = list(range(len(base_samples)))

        self.targets: List[int] = [y for _, y in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            rgb_img = self.transform(rgb_img)
        if self.return_index:
            return rgb_img, target, idx
        return rgb_img, target


class IndexedCIFAR100(Dataset):
    """CIFAR-100 wrapper supporting deterministic index slicing and optional index return."""

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[Callable] = None,
        indices: Optional[Sequence[int]] = None,
        download: bool = True,
        return_index: bool = False,
    ) -> None:
        self.base = CIFAR100(root=root, train=train, transform=None, download=download)
        self.transform = transform
        self.return_index = return_index
        self.classes = list(self.base.classes)
        if indices is not None:
            self.indices = list(indices)
        else:
            self.indices = list(range(len(self.base)))
        self.targets = [int(self.base.targets[i]) for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, target = self.base[self.indices[idx]]
        img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.return_index:
            return img, int(target), idx
        return img, int(target)


def build_dataset(
    dataset_name: str,
    data_root: str,
    split: str,
    transform: Optional[Callable] = None,
    indices: Optional[Sequence[int]] = None,
    selected_synsets: Optional[Sequence[str]] = None,
    download: bool = True,
    return_index: bool = False,
) -> Dataset:
    name = dataset_name.lower()
    if name == "cifar100":
        is_train = split in ("train", "train_main", "val_main", "train_probe", "val_probe")
        return IndexedCIFAR100(
            root=data_root,
            train=is_train,
            transform=transform,
            indices=indices,
            download=download,
            return_index=return_index,
        )
    if name in ("imagenet30", "imagenet20", "imagenet100"):
        raw_split = "test" if split == "test" else "train"
        return ImageNet100ShardedDataset(
            root=data_root,
            split=raw_split,
            transform=transform,
            selected_synsets=selected_synsets,
            indices=indices,
            return_index=return_index,
        )
    raise ValueError(f"Unsupported dataset_name: {dataset_name}")


def build_dataloaders(
    cfg: dict,
    split_file: Optional[str] = None,
    mode: str = "main",
    distributed: bool = False,
    seed: int = 42,
    train_eval_aug: bool = False,
    data_frac: float = 1.0,
    return_index_eval: bool = False,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build train, val, and (for mode='main') test DataLoaders.

    Args:
        cfg: dataset configuration dict.
        split_file: path to deterministic split JSON.
        mode: 'main' (90/10 train/val + official test) or 'probe' (80/20 of train_main).
        distributed: use DistributedSampler for DDP.
        seed: base seed for deterministic DataLoader workers & shuffling.
        train_eval_aug: if True, train loader uses eval transform (clean images).
        data_frac: fraction of train split to use (e.g. 0.25 for Stage C low-data regime).
        return_index_eval: return sample index from val/test loaders.
    """
    dataset_name = cfg["dataset_name"]
    data_root = cfg["data_root"]
    image_size = int(cfg.get("image_size", 224))
    cifar_mode = bool(cfg.get("cifar_mode", dataset_name.lower() == "cifar100"))
    use_randaugment = bool(cfg.get("use_randaugment", True))
    batch_size = int(cfg.get("batch_size", 128))
    num_workers = int(cfg.get("num_workers", 2))

    split_path = split_file or cfg.get("split_file")
    split_data = load_split_file(split_path) if split_path else None
    selected_synsets = None
    if split_data and dataset_name.lower() in ("imagenet30", "imagenet20"):
        selected_synsets = split_data["classes"]
    elif cfg.get("classes_file") and Path(cfg["classes_file"]).exists():
        with open(cfg["classes_file"], "r", encoding="utf-8") as f:
            selected_synsets = json.load(f)

    train_tf = (
        build_eval_transform(image_size=image_size, cifar_mode=cifar_mode)
        if train_eval_aug
        else build_train_transform(
            image_size=image_size,
            use_randaugment=use_randaugment,
            cifar_mode=cifar_mode,
        )
    )
    eval_tf = build_eval_transform(image_size=image_size, cifar_mode=cifar_mode)

    if split_data is not None:
        if mode == "main":
            train_indices = list(split_data["train_indices"])
            val_indices = list(split_data["val_indices"])
        elif mode == "probe":
            train_indices = list(split_data["probe_train_indices"])
            val_indices = list(split_data["probe_val_indices"])
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'main' or 'probe'.")
    else:
        train_indices = None
        val_indices = None

    if data_frac < 1.0 and train_indices is not None:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(train_indices), generator=g).tolist()
        keep_n = max(1, int(round(len(train_indices) * data_frac)))
        train_indices = sorted(train_indices[i] for i in perm[:keep_n])

    train_ds = build_dataset(
        dataset_name=dataset_name,
        data_root=data_root,
        split="train",
        transform=train_tf,
        indices=train_indices,
        selected_synsets=selected_synsets,
    )
    val_ds = build_dataset(
        dataset_name=dataset_name,
        data_root=data_root,
        split="train",
        transform=eval_tf,
        indices=val_indices,
        selected_synsets=selected_synsets,
        return_index=return_index_eval,
    )

    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=seed) if distributed else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if distributed else None

    worker_init = get_worker_init_fn(seed)
    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=(mode == "main"),
        worker_init_fn=worker_init,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
        worker_init_fn=worker_init,
    )

    test_loader = None
    if mode == "main":
        test_ds = build_dataset(
            dataset_name=dataset_name,
            data_root=data_root,
            split="test",
            transform=eval_tf,
            selected_synsets=selected_synsets,
            return_index=return_index_eval,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=False,
            worker_init_fn=worker_init,
        )

    return train_loader, val_loader, test_loader
