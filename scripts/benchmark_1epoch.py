"""Benchmark 1-epoch wall-clock time and peak VRAM across methods on Kaggle T4 (Week 1)."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import build_dataloaders
from src.losses.feature_baselines import NormalizedFeatureMapKDLoss
from src.losses.kd import compute_ce_loss, compute_kd_loss
from src.losses.sae_hurdle import SAEHurdleLoss
from src.models.backbones import create_student, create_teacher
from src.models.hooks import PatchResidualHook
from src.models.projectors import LinearFeatureProjector, SAEHurdleProjector
from src.models.sae import TopKSAE


def benchmark_method(
    cfg: dict,
    train_loader,
    method: str,
    k_frac: float = 0.10,
    max_batches: int = 50,
    device: torch.device = torch.device("cuda"),
) -> dict:
    use_amp = device.type == "cuda"
    blk = int(cfg.get("block_idx", 8))
    num_classes = int(cfg["num_classes"])

    student = create_student(cfg["student_arch"], num_classes=num_classes, pretrained=False).to(device)
    teacher = None
    sae = None
    projector = None
    loss_fn = None
    sel_idx = None

    if method != "ce_only":
        teacher = create_teacher(cfg["teacher_arch"], num_classes=num_classes, pretrained=False).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if method == "feature_map_norm":
        projector = LinearFeatureProjector(int(student.embed_dim), int(teacher.embed_dim)).to(device)
        loss_fn = NormalizedFeatureMapKDLoss().to(device)
    elif method == "sae_IxG":
        d_in = int(teacher.embed_dim)
        d_lat = int(cfg.get("sae", {}).get("d_latent", d_in * 8))
        k_act = int(cfg.get("sae", {}).get("k", 32))
        sae = TopKSAE(d_in=d_in, d_latent=d_lat, k=k_act).to(device).eval()
        for p in sae.parameters():
            p.requires_grad_(False)
        k_num = max(1, int(round(d_lat * k_frac)))
        sel_idx = torch.arange(k_num, device=device)
        projector = SAEHurdleProjector(int(student.embed_dim), k_num).to(device)
        loss_fn = SAEHurdleLoss(
            p_hat=torch.full((k_num,), 0.01, device=device),
            sigma=torch.ones(k_num, device=device),
        ).to(device)

    params = list(student.parameters()) + (list(projector.parameters()) if projector else [])
    optimizer = torch.optim.AdamW(params, lr=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_batches = min(max_batches, len(train_loader))
    warmup = min(5, max(1, n_batches // 5))
    t0 = None
    timed_batches = 0

    student.train()
    if projector:
        projector.train()

    for b_idx, batch in enumerate(train_loader):
        if b_idx >= n_batches:
            break
        if b_idx == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.monotonic()

        images = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)

        t_logits, t_patches = None, None
        if teacher is not None:
            with torch.no_grad():
                if projector is not None:
                    with PatchResidualHook(teacher, block_idx=blk) as th:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            t_logits = teacher(images)
                        t_patches = th.patch_tokens.detach()
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        t_logits = teacher(images)

        optimizer.zero_grad(set_to_none=True)
        if projector is not None:
            with PatchResidualHook(student, block_idx=blk) as sh:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    s_logits = student(images)
                s_patches = sh.patch_tokens
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                s_logits = student(images)
            s_patches = None

        loss = compute_ce_loss(s_logits, targets)
        if t_logits is not None:
            loss = loss + compute_kd_loss(s_logits, t_logits, temperature=4.0)
        if method == "feature_map_norm":
            loss = loss + 0.5 * loss_fn(projector(s_patches.float()), t_patches.float())
        elif method == "sae_IxG":
            with torch.no_grad():
                z_sub = sae.encode_dense_subset(t_patches, selected_indices=sel_idx)
            a_hat, m_hat = projector(s_patches.float())
            lf, _ = loss_fn(a_hat, m_hat, z_sub)
            loss = loss + 0.5 * lf

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if t0 is not None:
            timed_batches += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_vram_mb = 0.0

    elapsed = time.monotonic() - (t0 if t0 is not None else time.monotonic())
    sec_per_batch = elapsed / max(timed_batches, 1)
    est_sec_per_epoch = sec_per_batch * len(train_loader)
    est_100ep_hours = (est_sec_per_epoch * 100.0) / 3600.0

    return {
        "method": method,
        "k_frac": k_frac,
        "sec_per_batch": round(sec_per_batch, 4),
        "est_sec_per_epoch": round(est_sec_per_epoch, 2),
        "est_100ep_hours_1gpu": round(est_100ep_hours, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 1-epoch speed and VRAM on Kaggle T4.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out-json", type=str, default="/kaggle/working/benchmark_report.json")
    parser.add_argument("--max-batches", type=int, default=40)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, _ = build_dataloaders(cfg, mode="main", seed=42)

    configs_to_test = [
        ("ce_only", 0.10),
        ("logit_kd", 0.10),
        ("feature_map_norm", 0.10),
        ("sae_IxG", 0.10),
        ("sae_IxG", 1.00),
    ]
    results = []
    for method, kf in configs_to_test:
        res = benchmark_method(cfg, train_loader, method=method, k_frac=kf, max_batches=args.max_batches, device=device)
        results.append(res)
        print(res, flush=True)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dataset": cfg["dataset_name"], "device": str(device), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
