"""Generate deterministic stratified 90/10 main splits and 80/20 probe splits for all datasets."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import ImageNet100ShardedDataset, IndexedCIFAR100
from src.data.splits import generate_and_save_splits, select_imagenet30_synsets


def generate_cifar100_split(data_root: str, out_dir: Path, seed: int) -> None:
    ds = IndexedCIFAR100(root=data_root, train=True, download=True)
    out_file = out_dir / "cifar100_split.json"
    res = generate_and_save_splits(
        dataset_name="cifar100",
        labels=ds.targets,
        classes=ds.classes,
        out_path=str(out_file),
        seed=seed,
    )
    print(
        f"[cifar100] Saved {out_file} | train={len(res['train_indices'])} "
        f"val={len(res['val_indices'])} probe_tr={len(res['probe_train_indices'])} "
        f"probe_val={len(res['probe_val_indices'])}"
    )


def generate_imagenet_splits(data_root: str, out_dir: Path, seed: int, include_in30: bool, include_in100: bool) -> None:
    root = Path(data_root)
    labels_json = root / "Labels.json"
    if not labels_json.exists():
        raise FileNotFoundError(f"Labels.json not found under {root}")

    shards = sorted(p.name for p in root.glob("train.X*") if p.is_dir())
    print(f"[Inspect] Found shards under {root}: {shards}")

    if include_in30:
        in30_classes = select_imagenet30_synsets(str(labels_json), num_classes=30)
        classes_path = out_dir / "imagenet30_classes.json"
        classes_path.parent.mkdir(parents=True, exist_ok=True)
        with open(classes_path, "w", encoding="utf-8") as f:
            json.dump(in30_classes, f, indent=2)

        ds30_tr = ImageNet100ShardedDataset(str(root), split="train", selected_synsets=in30_classes)
        ds30_te = ImageNet100ShardedDataset(str(root), split="test", selected_synsets=in30_classes)
        out30 = out_dir / "imagenet30_split.json"
        res30 = generate_and_save_splits(
            dataset_name="imagenet30",
            labels=ds30_tr.targets,
            classes=in30_classes,
            out_path=str(out30),
            seed=seed,
        )
        print(
            f"[imagenet30] Saved {out30} | classes=30 train={len(res30['train_indices'])} "
            f"val={len(res30['val_indices'])} test={len(ds30_te)}"
        )

    if include_in100:
        ds100_tr = ImageNet100ShardedDataset(str(root), split="train")
        ds100_te = ImageNet100ShardedDataset(str(root), split="test")
        out100 = out_dir / "imagenet100_split.json"
        res100 = generate_and_save_splits(
            dataset_name="imagenet100",
            labels=ds100_tr.targets,
            classes=ds100_tr.classes,
            out_path=str(out100),
            seed=seed,
        )
        print(
            f"[imagenet100] Saved {out100} | classes=100 train={len(res100['train_indices'])} "
            f"val={len(res100['val_indices'])} test={len(ds100_te)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic dataset split JSONs.")
    parser.add_argument("--dataset", type=str, choices=("cifar100", "imagenet30", "imagenet100", "all"), required=True)
    parser.add_argument("--cifar-root", type=str, default="/tmp/data/cifar100")
    parser.add_argument("--imagenet-root", type=str, default="/kaggle/input/datasets/ambityga/imagenet100")
    parser.add_argument("--out-dir", type=str, default="configs/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("cifar100", "all"):
        generate_cifar100_split(args.cifar_root, out_dir, args.seed)
    if args.dataset in ("imagenet30", "imagenet100", "all"):
        generate_imagenet_splits(
            args.imagenet_root,
            out_dir,
            args.seed,
            include_in30=args.dataset in ("imagenet30", "all"),
            include_in100=args.dataset in ("imagenet100", "all"),
        )


if __name__ == "__main__":
    main()
