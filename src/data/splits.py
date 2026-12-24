import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def select_imagenet30_synsets(labels_json_path: str, num_classes: int = 30) -> List[str]:
    """Deterministically select `num_classes` evenly-spaced synsets across sorted Labels.json.

    Because ImageNet WordNet synsets are ordered roughly by taxonomic group,
    evenly-spaced selection across sorted synsets yields broad visual diversity.
    """
    with open(labels_json_path, "r", encoding="utf-8") as f:
        raw_labels: Dict[str, str] = json.load(f)

    all_synsets = sorted(raw_labels.keys())
    if num_classes > len(all_synsets):
        raise ValueError(f"Requested {num_classes} classes, but Labels.json has {len(all_synsets)}.")

    idxs = np.linspace(0, len(all_synsets) - 1, num=num_classes, dtype=int)
    selected = [all_synsets[i] for i in idxs]
    assert len(set(selected)) == num_classes, "Duplicate synsets selected."
    return selected


def make_stratified_split(
    labels: Sequence[int],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Produce deterministic stratified train/val index lists."""
    y = np.asarray(labels, dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(y)), y))
    return sorted(int(i) for i in train_idx), sorted(int(i) for i in val_idx)


def generate_and_save_splits(
    dataset_name: str,
    labels: Sequence[int],
    classes: Sequence[str],
    out_path: str,
    val_ratio: float = 0.10,
    probe_val_ratio: float = 0.20,
    seed: int = 42,
) -> dict:
    """Create deterministic main (90/10) and probe (80/20 of train_main) splits and save to JSON."""
    train_indices, val_indices = make_stratified_split(labels, val_ratio=val_ratio, seed=seed)

    train_labels = [int(labels[i]) for i in train_indices]
    probe_tr_rel, probe_va_rel = make_stratified_split(
        train_labels,
        val_ratio=probe_val_ratio,
        seed=seed + 1,
    )
    probe_train_indices = sorted(train_indices[i] for i in probe_tr_rel)
    probe_val_indices = sorted(train_indices[i] for i in probe_va_rel)

    # Zero-leakage invariant checks
    assert set(train_indices).isdisjoint(set(val_indices))
    assert set(probe_train_indices).isdisjoint(set(probe_val_indices))
    assert set(probe_train_indices).union(set(probe_val_indices)) == set(train_indices)

    payload = {
        "dataset_name": dataset_name,
        "seed": seed,
        "val_ratio": val_ratio,
        "probe_val_ratio": probe_val_ratio,
        "num_classes": len(classes),
        "classes": list(classes),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "probe_train_indices": probe_train_indices,
        "probe_val_indices": probe_val_indices,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_split_file(split_path: str) -> dict:
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)
