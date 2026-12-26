import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import yaml

from src.data.augment import BatchMixupCutmix
from src.data.datasets import build_dataloaders
from src.losses.feature_baselines import NormalizedFeatureMapKDLoss, NormalizedHuberTargetLoss
from src.losses.kd import compute_ce_loss, compute_kd_loss
from src.losses.sae_hurdle import SAEHurdleLoss
from src.models.backbones import create_student, create_teacher
from src.models.hooks import PatchResidualHook
from src.models.projectors import (
    FixedBasisTarget,
    LinearFeatureProjector,
    SAEHurdleMLPProjector,
    SAEHurdleProjector,
)
from src.models.sae import TopKSAE
from src.utils.checkpoint import WallClockGuard, load_checkpoint, save_checkpoint
from src.utils.seed import capture_rng_state, restore_rng_state, seed_everything
from src.utils.comet_logger import ExperimentLogger

METHOD_TO_SELECTION_KEY = {
    "sae_random_freq": "freq_matched_random",
    "sae_freq": "frequency",
    "sae_I": "I_only",
    "sae_G": "G_only",
    "sae_IxG": "I_x_G_pct",
    "sae_IxG_raw": "I_x_G_raw",
    "sae_Icls_xG": "I_cls_x_G_pct",
    "sae_huber_only": "I_x_G_pct",
}

ALL_METHODS = (
    "ce_only",
    "logit_kd",
    "feature_map_norm",
    "pca_huber",
    "random_proj_huber",
    "sae_huber_only",
    "sae_random_freq",
    "sae_freq",
    "sae_I",
    "sae_G",
    "sae_IxG",
    "sae_IxG_raw",
    "sae_Icls_xG",
)


def _init_distributed() -> Tuple[bool, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return True, rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def _unwrap(module: Optional[nn.Module]) -> Optional[nn.Module]:
    if isinstance(module, DDP):
        return module.module
    return module


@torch.no_grad()
def _collect_teacher_patches_for_basis(
    teacher: nn.Module,
    loader: DataLoader,
    block_idx: int,
    device: torch.device,
    max_tokens: int = 65536,
) -> torch.Tensor:
    teacher.eval()
    use_amp = device.type == "cuda"
    collected = []
    n_tok = 0
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        with PatchResidualHook(teacher, block_idx=block_idx) as hook:
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _ = teacher(images)
            patches = hook.patch_tokens.detach().float().reshape(-1, teacher.embed_dim).cpu()
            collected.append(patches)
            n_tok += patches.shape[0]
        if n_tok >= max_tokens:
            break
    return torch.cat(collected, dim=0)[:max_tokens]


@torch.no_grad()
def evaluate_student_val(
    student: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    distributed: bool = False,
) -> Dict[str, float]:
    model = _unwrap(student)
    model.eval()
    correct = torch.tensor(0.0, device=device)
    total = torch.tensor(0.0, device=device)
    loss_sum = torch.tensor(0.0, device=device)
    use_amp = device.type == "cuda"

    for batch in val_loader:
        images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss = compute_ce_loss(logits, targets)
        preds = logits.argmax(dim=-1)
        correct += (preds == targets).float().sum()
        total += float(targets.size(0))
        loss_sum += loss.detach() * float(targets.size(0))

    if distributed:
        dist.all_reduce(correct, op=dist.ReduceOp.SUM)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)

    tot = max(float(total.item()), 1.0)
    return {
        "val_top1": 100.0 * float(correct.item()) / tot,
        "val_loss": float(loss_sum.item()) / tot,
    }


def _cosine_lr_lambda(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def train_student(
    cfg: dict,
    method: str,
    out_dir: str,
    seed: int = 0,
    alpha: float = 1.0,
    beta: float = 0.5,
    temperature: float = 4.0,
    k_frac: float = 0.10,
    block_idx: Optional[int] = None,
    student_arch: Optional[str] = None,
    projector_type: str = "linear",
    mlp_hidden_dim: int = 512,
    use_mixup: Optional[bool] = None,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    data_frac: float = 1.0,
    teacher_ckpt: Optional[str] = None,
    sae_ckpt: Optional[str] = None,
    selection_json: Optional[str] = None,
    selection_tensors: Optional[str] = None,
    basis_ckpt: Optional[str] = None,
    resume_path: Optional[str] = None,
    max_wall_hours: float = 11.2,
    use_comet: bool = True,
    # Optional in-memory overrides for CPU smoke tests
    loaders_override: Optional[Tuple[DataLoader, DataLoader, Optional[DataLoader]]] = None,
    teacher_override: Optional[nn.Module] = None,
    student_override: Optional[nn.Module] = None,
    sae_override: Optional[TopKSAE] = None,
    selection_dict_override: Optional[dict] = None,
    stats_override: Optional[Dict[str, torch.Tensor]] = None,
    device_override: Optional[str] = None,
) -> Dict[str, object]:
    """Unified trainer for all Stage A/B/C baselines and selective SAE distillation methods."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {ALL_METHODS}")

    if device_override is not None:
        distributed, rank, world_size, device = False, 0, 1, torch.device(device_override)
    else:
        distributed, rank, world_size, device = _init_distributed()

    is_main = rank == 0
    seed_everything(seed + rank)
    use_amp = device.type == "cuda"

    blk = int(block_idx if block_idx is not None else cfg.get("block_idx", 8))
    num_classes = int(cfg["num_classes"])
    total_epochs = int(epochs if epochs is not None else cfg.get("epochs", 100))
    warmup_epochs = int(cfg.get("warmup_epochs", 5))
    base_lr = float(lr if lr is not None else cfg.get("lr", 5e-4))
    wd = float(cfg.get("weight_decay", 0.05))
    mixup_enabled = bool(use_mixup if use_mixup is not None else cfg.get("use_mixup_cutmix", False))
    s_arch = student_arch or cfg["student_arch"]

    if loaders_override is not None:
        train_loader, val_loader, test_loader = loaders_override
    else:
        train_loader, val_loader, test_loader = build_dataloaders(
            cfg,
            mode="main",
            distributed=distributed,
            seed=seed,
            data_frac=data_frac,
        )

    # Build student
    student: nn.Module = (
        student_override
        if student_override is not None
        else create_student(arch=s_arch, num_classes=num_classes, pretrained=False)
    ).to(device)
    d_student = int(student.embed_dim)

    # Build frozen teacher (if method uses teacher)
    teacher: Optional[nn.Module] = None
    if method != "ce_only":
        if teacher_override is not None:
            teacher = teacher_override.to(device)
        else:
            if not teacher_ckpt:
                raise ValueError(f"Method '{method}' requires --teacher-ckpt.")
            teacher = create_teacher(
                arch=cfg["teacher_arch"],
                num_classes=num_classes,
                pretrained=False,
                ckpt_path=teacher_ckpt,
            ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # Build feature targets, projector, and feature loss
    sae: Optional[TopKSAE] = None
    selected_idx_tensor: Optional[torch.Tensor] = None
    basis_target: Optional[FixedBasisTarget] = None
    projector: Optional[nn.Module] = None
    feature_loss_fn: Optional[nn.Module] = None
    sae_sigma_sub: Optional[torch.Tensor] = None

    needs_sae = method in METHOD_TO_SELECTION_KEY
    needs_basis = method in ("pca_huber", "random_proj_huber")

    if needs_sae:
        if sae_override is not None:
            sae = sae_override.to(device)
        else:
            if not sae_ckpt:
                raise ValueError(f"Method '{method}' requires --sae-ckpt.")
            ckpt_sae = load_checkpoint(sae_ckpt)
            sae = TopKSAE(
                d_in=int(ckpt_sae["d_in"]),
                d_latent=int(ckpt_sae["d_latent"]),
                k=int(ckpt_sae["k"]),
            ).to(device)
            sae.load_state_dict(ckpt_sae["sae"])
        sae.eval()
        for p in sae.parameters():
            p.requires_grad_(False)

        if selection_dict_override is not None:
            sel_data = selection_dict_override
        else:
            if not selection_json:
                raise ValueError(f"Method '{method}' requires --selection-json.")
            with open(selection_json, "r", encoding="utf-8") as f:
                sel_data = json.load(f)

        k_key = f"k_{int(round(k_frac * 100))}"
        sel_key = METHOD_TO_SELECTION_KEY[method]
        sel_indices = sel_data["selections"][k_key][sel_key]
        selected_idx_tensor = torch.tensor(sel_indices, dtype=torch.long, device=device)
        num_k = len(sel_indices)

        if stats_override is not None:
            stats = stats_override
        else:
            if not selection_tensors:
                raise ValueError(f"Method '{method}' requires --selection-tensors.")
            stats = load_checkpoint(selection_tensors)

        p_hat_sub = stats["p_hat"].index_select(0, selected_idx_tensor.cpu()).to(device)
        sigma_sub = stats["sigma"].index_select(0, selected_idx_tensor.cpu()).to(device)
        sae_sigma_sub = sigma_sub.clamp_min(1e-6)

        if method == "sae_huber_only":
            projector = LinearFeatureProjector(d_student, num_k).to(device)
            feature_loss_fn = NormalizedHuberTargetLoss(delta=1.0).to(device)
        else:
            if projector_type == "mlp":
                projector = SAEHurdleMLPProjector(d_student, num_k, hidden_dim=mlp_hidden_dim).to(device)
            else:
                projector = SAEHurdleProjector(d_student, num_k).to(device)
            feature_loss_fn = SAEHurdleLoss(
                p_hat=p_hat_sub,
                sigma=sigma_sub,
                w_max=20.0,
                tau=4.0,
                huber_delta=1.0,
                lambda_mag=1.0,
            ).to(device)

    elif method == "feature_map_norm":
        assert teacher is not None
        projector = LinearFeatureProjector(d_student, int(teacher.embed_dim)).to(device)
        feature_loss_fn = NormalizedFeatureMapKDLoss(mse_weight=0.5, cos_weight=0.5).to(device)

    elif needs_basis:
        assert teacher is not None
        # Match target dimension K to SAE K% dimension if selection JSON provided, else default 10% of 8*d_teacher
        if selection_dict_override is not None:
            k_key = f"k_{int(round(k_frac * 100))}"
            k_dim = len(selection_dict_override["selections"][k_key]["I_x_G_pct"])
        elif selection_json and Path(selection_json).exists():
            with open(selection_json, "r", encoding="utf-8") as f:
                sd = json.load(f)
            k_key = f"k_{int(round(k_frac * 100))}"
            k_dim = len(sd["selections"][k_key]["I_x_G_pct"])
        else:
            k_dim = max(1, int(round(int(teacher.embed_dim) * 8 * k_frac)))

        if basis_ckpt and Path(basis_ckpt).exists():
            b_state = load_checkpoint(basis_ckpt)
            basis_target = FixedBasisTarget(
                basis=b_state["basis"],
                mean=b_state["mean"],
                target_std=b_state["target_std"],
            ).to(device)
            k_dim = int(b_state["basis"].shape[1])
        else:
            acts = _collect_teacher_patches_for_basis(teacher, train_loader, block_idx=blk, device=device)
            if method == "pca_huber":
                basis_target = FixedBasisTarget.fit_pca(acts, k_dim=k_dim).to(device)
            else:
                basis_target = FixedBasisTarget.build_orthogonal_random(acts, k_dim=k_dim, seed=seed).to(device)
            if is_main:
                save_checkpoint(
                    str(Path(out_dir) / f"{method}_basis.pt"),
                    {
                        "basis": basis_target.basis.cpu(),
                        "mean": basis_target.mean.cpu(),
                        "target_std": basis_target.target_std.cpu(),
                    },
                )
        if distributed:
            dist.broadcast(basis_target.basis, src=0)
            dist.broadcast(basis_target.mean, src=0)
            dist.broadcast(basis_target.target_std, src=0)
        basis_target.eval()
        projector = LinearFeatureProjector(d_student, k_dim).to(device)
        feature_loss_fn = NormalizedHuberTargetLoss(delta=1.0).to(device)

    # Wrap DDP if multi-GPU
    if distributed:
        student = DDP(student, device_ids=[device.index] if device.type == "cuda" else None)
        if projector is not None:
            projector = DDP(projector, device_ids=[device.index] if device.type == "cuda" else None)

    params = list(student.parameters()) + (list(projector.parameters()) if projector is not None else [])
    optimizer = torch.optim.AdamW(params, lr=base_lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: _cosine_lr_lambda(ep, total_epochs, warmup_epochs),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mixup_fn = (
        BatchMixupCutmix(
            num_classes=num_classes,
            mixup_alpha=float(cfg.get("mixup_alpha", 0.8)),
            cutmix_alpha=float(cfg.get("cutmix_alpha", 1.0)),
        )
        if mixup_enabled
        else None
    )

    start_epoch = 0
    best_val_acc = -1.0
    if resume_path and Path(resume_path).exists():
        ckpt = load_checkpoint(resume_path, map_location="cpu")
        _unwrap(student).load_state_dict(ckpt["model"])
        if projector is not None and ckpt.get("projector") is not None:
            _unwrap(projector).load_state_dict(ckpt["projector"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if use_amp and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        restore_rng_state(ckpt.get("rng_state", {}))

    k_tag = int(round(k_frac * 100))
    mix_tag = "mix" if mixup_enabled else "nomix"
    run_id = (
        f"{cfg['dataset_name']}_{s_arch}_{method}_b{blk + 1}_{projector_type}"
        f"_a{alpha}_T{temperature}_k{k_tag}_bt{beta}_{mix_tag}_s{seed}"
    )
    run_cfg = {
        **cfg,
        "method": method,
        "alpha": alpha,
        "beta": beta,
        "temperature": temperature,
        "k_frac": k_frac,
        "block_idx": blk,
        "student_arch": s_arch,
        "projector_type": projector_type,
        "use_mixup_cutmix": mixup_enabled,
        "data_frac": data_frac,
        "seed": seed,
    }
    logger = ExperimentLogger(
        run_dir=out_dir,
        run_id=run_id,
        config=run_cfg,
        use_comet=use_comet,
        is_main_process=is_main,
        tags=[cfg["dataset_name"], method, projector_type],
    )
    guard = WallClockGuard(max_hours=max_wall_hours)
    out_path = Path(out_dir)
    if is_main:
        out_path.mkdir(parents=True, exist_ok=True)

    train_start = time.monotonic()
    last_train_loss = 0.0

    for epoch in range(start_epoch, total_epochs):
        if distributed and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        student.train()
        if projector is not None:
            projector.train()

        ce_sum = 0.0
        kd_sum = 0.0
        feat_sum = 0.0
        tot_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            images = batch[0].to(device, non_blocking=True)
            targets = batch[1].to(device, non_blocking=True)

            if mixup_fn is not None:
                images, targets_for_ce, _ = mixup_fn(images, targets)
            else:
                targets_for_ce = targets

            # Online teacher (+ SAE / FixedBasis) on the EXACT same augmented batch
            t_logits = None
            t_patches = None
            if teacher is not None:
                with torch.no_grad():
                    if projector is not None:
                        with PatchResidualHook(teacher, block_idx=blk) as t_hook:
                            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                t_logits = teacher(images)
                            t_patches = t_hook.patch_tokens.detach()
                    else:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            t_logits = teacher(images)

            # Student forward (hooked only if feature distillation active)
            optimizer.zero_grad(set_to_none=True)
            if projector is not None:
                with PatchResidualHook(_unwrap(student), block_idx=blk) as s_hook:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        s_logits = student(images)
                    s_patches = s_hook.patch_tokens
            else:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    s_logits = student(images)
                s_patches = None

            # Compute losses strictly in fp32
            loss_ce = compute_ce_loss(s_logits, targets_for_ce)
            loss_kd = (
                compute_kd_loss(s_logits, t_logits, temperature=temperature)
                if t_logits is not None and alpha > 0.0
                else torch.zeros((), device=device, dtype=torch.float32)
            )
            loss_feat = torch.zeros((), device=device, dtype=torch.float32)

            if projector is not None and feature_loss_fn is not None and s_patches is not None and t_patches is not None:
                if needs_sae and sae is not None and selected_idx_tensor is not None:
                    with torch.no_grad():
                        z_sub = sae.encode_dense_subset(t_patches, selected_indices=selected_idx_tensor)
                    if method == "sae_huber_only":
                        s_pred = projector(s_patches.float())
                        loss_feat = feature_loss_fn(s_pred, z_sub / sae_sigma_sub)
                    else:
                        a_hat, m_hat = projector(s_patches.float())
                        loss_feat, _ = feature_loss_fn(a_hat, m_hat, z_sub)
                elif method == "feature_map_norm":
                    s_proj = projector(s_patches.float())
                    loss_feat = feature_loss_fn(s_proj, t_patches.float())
                elif needs_basis and basis_target is not None:
                    with torch.no_grad():
                        target_proj = basis_target(t_patches)
                    s_pred = projector(s_patches.float())
                    loss_feat = feature_loss_fn(s_pred, target_proj)

            total_loss = loss_ce + alpha * loss_kd + beta * loss_feat

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            ce_sum += float(loss_ce.item())
            kd_sum += float(loss_kd.item())
            feat_sum += float(loss_feat.item())
            tot_sum += float(total_loss.item())
            n_batches += 1

        scheduler.step()
        val_res = evaluate_student_val(student, val_loader, device=device, distributed=distributed)
        denom = max(n_batches, 1)
        last_train_loss = tot_sum / denom

        if is_main:
            ep_metrics = {
                "epoch": epoch,
                "train_total_loss": last_train_loss,
                "train_ce_loss": ce_sum / denom,
                "train_kd_loss": kd_sum / denom,
                "train_feat_loss": feat_sum / denom,
                "val_top1": val_res["val_top1"],
                "val_loss": val_res["val_loss"],
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_hours": guard.elapsed_hours(),
            }
            logger.log(ep_metrics, step=epoch)
            print(
                f"[{method}] Ep {epoch + 1}/{total_epochs} | "
                f"tot={ep_metrics['train_total_loss']:.4f} feat={ep_metrics['train_feat_loss']:.4f} "
                f"val_top1={ep_metrics['val_top1']:.2f}%",
                flush=True,
            )

            if val_res["val_top1"] > best_val_acc:
                best_val_acc = val_res["val_top1"]
                save_checkpoint(
                    str(out_path / "best_student.pt"),
                    {
                        "model": _unwrap(student).state_dict(),
                        "arch": s_arch,
                        "num_classes": num_classes,
                        "method": method,
                        "seed": seed,
                        "epoch": epoch,
                        "val_top1": best_val_acc,
                    },
                )

            save_checkpoint(
                str(out_path / "last_ckpt.pt"),
                {
                    "model": _unwrap(student).state_dict(),
                    "projector": _unwrap(projector).state_dict() if projector is not None else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "rng_state": capture_rng_state(),
                },
            )

        stop_flag = torch.tensor(1 if guard.should_stop() else 0, device=device)
        if distributed:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            if is_main:
                print(f"[{method}] WallClockGuard reached ({guard.elapsed_hours():.2f}h). Exiting cleanly.")
            break

    wall_hours = (time.monotonic() - train_start) / 3600.0
    summary = {
        "method": method,
        "seed": seed,
        "best_val_top1": best_val_acc,
        "last_train_loss": last_train_loss,
        "wall_hours": wall_hours,
        "gpu_hours_est": wall_hours * world_size,
        "student_params": sum(p.numel() for p in _unwrap(student).parameters()),
    }
    if is_main:
        logger.log_summary(summary)
        logger.finish()

    if distributed:
        dist.destroy_process_group()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified student trainer for selective SAE distillation.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--method", type=str, required=True, choices=ALL_METHODS)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--k-frac", type=float, default=0.10)
    parser.add_argument("--block-idx", type=int, default=None)
    parser.add_argument("--student-arch", type=str, default=None)
    parser.add_argument("--projector", type=str, default="linear", choices=("linear", "mlp"))
    parser.add_argument("--mlp-hidden-dim", type=int, default=512)
    parser.add_argument("--use-mixup", action="store_true", default=None)
    parser.add_argument("--no-mixup", dest="use_mixup", action="store_false")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--data-frac", type=float, default=1.0)
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--sae-ckpt", type=str, default=None)
    parser.add_argument("--selection-json", type=str, default=None)
    parser.add_argument("--selection-tensors", type=str, default=None)
    parser.add_argument("--basis-ckpt", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-wall-hours", type=float, default=11.2)
    parser.add_argument("--no-comet", "--no-wandb", dest="no_comet", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_student(
        cfg=cfg,
        method=args.method,
        out_dir=args.out_dir,
        seed=args.seed,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
        k_frac=args.k_frac,
        block_idx=args.block_idx,
        student_arch=args.student_arch,
        projector_type=args.projector,
        mlp_hidden_dim=args.mlp_hidden_dim,
        use_mixup=args.use_mixup,
        epochs=args.epochs,
        lr=args.lr,
        data_frac=args.data_frac,
        teacher_ckpt=args.teacher_ckpt,
        sae_ckpt=args.sae_ckpt,
        selection_json=args.selection_json,
        selection_tensors=args.selection_tensors,
        basis_ckpt=args.basis_ckpt,
        resume_path=args.resume,
        max_wall_hours=args.max_wall_hours,
        use_comet=not args.no_comet,
    )


if __name__ == "__main__":
    main()
