import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import yaml

from src.data.augment import IMAGENET_MEAN, IMAGENET_STD
from src.data.corruptions import CORRUPTION_NAMES, CorruptedDatasetWrapper
from src.data.datasets import build_dataloaders, build_dataset
from src.data.splits import load_split_file
from src.models.backbones import create_student, create_teacher
from src.utils.checkpoint import load_checkpoint


@torch.no_grad()
def evaluate_clean_test(
    student: nn.Module,
    test_loader: DataLoader,
    num_classes: int,
    teacher: Optional[nn.Module] = None,
    worst_k: int = 10,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Evaluate clean test Top-1, per-class & worst-K accuracy, teacher agreement & KL."""
    student.eval().to(device)
    if teacher is not None:
        teacher.eval().to(device)
    use_amp = device.type == "cuda"

    all_preds = []
    all_targets = []
    agree_count = 0
    kl_sum = 0.0
    total = 0

    for batch in test_loader:
        images = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            s_logits = student(images)
        s_preds = s_logits.argmax(dim=-1)
        all_preds.append(s_preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

        if teacher is not None:
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                t_logits = teacher(images)
            t_preds = t_logits.argmax(dim=-1)
            agree_count += int((s_preds == t_preds).sum().item())
            p_t = F.softmax(t_logits.float(), dim=-1)
            log_p_t = F.log_softmax(t_logits.float(), dim=-1)
            log_p_s = F.log_softmax(s_logits.float(), dim=-1)
            kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
            kl_sum += float(kl.sum().item())

        total += int(targets.size(0))

    preds_np = np.concatenate(all_preds, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    correct_np = (preds_np == targets_np).astype(np.int32)
    top1 = 100.0 * float(correct_np.mean())

    per_class_acc: List[float] = []
    for c in range(num_classes):
        mask = targets_np == c
        if mask.any():
            per_class_acc.append(100.0 * float(correct_np[mask].mean()))
        else:
            per_class_acc.append(float("nan"))

    valid_cls_acc = sorted(a for a in per_class_acc if not np.isnan(a))
    eff_k = min(worst_k, len(valid_cls_acc))
    worst_k_acc = float(np.mean(valid_cls_acc[:eff_k])) if eff_k > 0 else 0.0

    result: Dict[str, object] = {
        "top1": top1,
        "worst_k": eff_k,
        "worst_k_acc": worst_k_acc,
        "per_class_acc": per_class_acc,
        "num_test_images": int(total),
        "student_params": int(sum(p.numel() for p in student.parameters())),
        "preds_np": preds_np,
        "targets_np": targets_np,
        "correct_np": correct_np,
    }
    if teacher is not None:
        result["teacher_agreement"] = 100.0 * float(agree_count) / max(total, 1)
        result["teacher_kl"] = float(kl_sum) / max(total, 1)
    return result


@torch.no_grad()
def evaluate_imagenetc_on_the_fly(
    student: nn.Module,
    cfg: dict,
    corruptions: Sequence[str] = CORRUPTION_NAMES,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Evaluate student robustness across ImageNet-C corruptions generated deterministically on-the-fly."""
    student.eval().to(device)
    use_amp = device.type == "cuda"

    dataset_name = cfg["dataset_name"]
    image_size = int(cfg.get("image_size", 224))
    cifar_mode = bool(cfg.get("cifar_mode", dataset_name.lower() == "cifar100"))
    split_data = load_split_file(cfg["split_file"]) if cfg.get("split_file") and Path(cfg["split_file"]).exists() else None
    selected_synsets = split_data["classes"] if split_data and dataset_name.lower() in ("imagenet30", "imagenet20") else None

    base_test = build_dataset(
        dataset_name=dataset_name,
        data_root=cfg["data_root"],
        split="test",
        transform=None,
        selected_synsets=selected_synsets,
    )

    if cifar_mode:
        pre_tf = transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)
    else:
        resize_dim = int(round(image_size * 256 / 224))
        pre_tf = transforms.Compose([
            transforms.Resize(resize_dim, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ])
    post_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    per_corruption: Dict[str, Dict[str, float]] = {}
    all_accs: List[float] = []

    for cname in corruptions:
        sev_accs = {}
        for sev in severities:
            ds_c = CorruptedDatasetWrapper(
                base_dataset=base_test,
                corruption_name=cname,
                severity=int(sev),
                pre_transform=pre_tf,
                post_transform=post_tf,
            )
            loader = DataLoader(
                ds_c,
                batch_size=int(cfg.get("batch_size", 128)),
                shuffle=False,
                num_workers=int(cfg.get("num_workers", 2)),
                pin_memory=(device.type == "cuda"),
            )
            correct = 0
            total = 0
            for images, targets in loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = student(images)
                correct += int((logits.argmax(dim=-1) == targets).sum().item())
                total += int(targets.size(0))
            acc = 100.0 * correct / max(total, 1)
            sev_accs[f"sev{sev}"] = acc
            all_accs.append(acc)
        sev_accs["mean"] = float(np.mean(list(sev_accs.values())))
        per_corruption[cname] = sev_accs

    mean_acc = float(np.mean(all_accs)) if all_accs else 0.0
    return {
        "imagenetc_mean_acc": mean_acc,
        "imagenetc_mean_err": 100.0 - mean_acc,
        "per_corruption": per_corruption,
    }


def evaluate_student(
    cfg: dict,
    student_ckpt: str,
    out_dir: str,
    teacher_ckpt: Optional[str] = None,
    run_imagenetc: bool = False,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    worst_k: int = 10,
    device: Optional[str] = None,
) -> Dict[str, object]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = load_checkpoint(student_ckpt, map_location="cpu")
    s_arch = ckpt.get("arch", cfg["student_arch"])
    num_classes = int(ckpt.get("num_classes", cfg["num_classes"]))

    student = create_student(arch=s_arch, num_classes=num_classes, pretrained=False)
    student.load_state_dict(ckpt["model"], strict=True)

    teacher = None
    if teacher_ckpt:
        teacher = create_teacher(
            arch=cfg["teacher_arch"],
            num_classes=num_classes,
            pretrained=False,
            ckpt_path=teacher_ckpt,
        )

    _, _, test_loader = build_dataloaders(cfg, mode="main", seed=42)
    assert test_loader is not None

    clean_res = evaluate_clean_test(
        student=student,
        test_loader=test_loader,
        num_classes=num_classes,
        teacher=teacher,
        worst_k=worst_k,
        device=dev,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path / "preds.npz"),
        preds=clean_res.pop("preds_np"),
        targets=clean_res.pop("targets_np"),
        correct=clean_res.pop("correct_np"),
    )

    report: Dict[str, object] = {"clean_test": clean_res}
    if run_imagenetc:
        report["imagenetc"] = evaluate_imagenetc_on_the_fly(
            student=student,
            cfg=cfg,
            severities=severities,
            device=dev,
        )

    with open(out_path / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Eval] Top-1={clean_res['top1']:.2f}% | Worst-{clean_res['worst_k']}={clean_res['worst_k_acc']:.2f}%")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained student checkpoint (clean + ImageNet-C).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--student-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--imagenetc", action="store_true")
    parser.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--worst-k", type=int, default=10)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    evaluate_student(
        cfg=cfg,
        student_ckpt=args.student_ckpt,
        out_dir=args.out_dir,
        teacher_ckpt=args.teacher_ckpt,
        run_imagenetc=args.imagenetc,
        severities=args.severities,
        worst_k=args.worst_k,
    )


if __name__ == "__main__":
    main()
