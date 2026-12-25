import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.datasets import build_dataloaders
from src.models.backbones import create_teacher
from src.models.hooks import PatchResidualHook
from src.models.sae import TopKSAE
from src.utils.checkpoint import WallClockGuard, save_checkpoint
from src.utils.seed import seed_everything
from src.utils.comet_logger import ExperimentLogger


@torch.no_grad()
def evaluate_sae_quality(
    teacher: nn.Module,
    sae: TopKSAE,
    loader: DataLoader,
    block_idx: int,
    device: torch.device,
) -> Dict[str, float]:
    """Validate SAE FVE, dead features, and teacher Top-1 drop + KL under reconstruction replacement."""
    teacher.eval()
    sae.eval()
    use_amp = device.type == "cuda"

    total_var = 0.0
    unexplained_var = 0.0
    sum_x = None
    sum_sq_x = 0.0
    total_tokens = 0
    seen_active = torch.zeros(sae.d_latent, dtype=torch.bool, device=device)

    orig_correct = 0
    recon_correct = 0
    kl_sum = 0.0
    total_imgs = 0

    for batch in loader:
        images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        b = images.size(0)

        with PatchResidualHook(teacher, block_idx=block_idx) as hook:
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                orig_logits = teacher(images)
            patches = hook.patch_tokens.float()

        sae_out = sae(patches)
        x_flat = patches.reshape(-1, sae.d_in)
        x_hat_flat = sae_out["x_hat"].reshape(-1, sae.d_in)
        unexplained_var += float((x_flat - x_hat_flat).pow(2).sum().item())
        if sum_x is None:
            sum_x = x_flat.sum(dim=0, dtype=torch.float64)
        else:
            sum_x += x_flat.sum(dim=0, dtype=torch.float64)
        sum_sq_x += float(x_flat.pow(2).sum().item())
        total_tokens += x_flat.shape[0]

        act_mask = sae_out["topk_vals"] > 0
        if act_mask.any():
            seen_active[sae_out["topk_idx"][act_mask]] = True

        # Evaluate teacher accuracy & KL when replacing block residual patches with SAE reconstruction
        def _replace_with_recon(p_tok: torch.Tensor) -> torch.Tensor:
            return sae(p_tok)["x_hat"].to(p_tok.dtype)

        with PatchResidualHook(teacher, block_idx=block_idx, patch_modifier=_replace_with_recon):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                recon_logits = teacher(images)

        orig_correct += int((orig_logits.argmax(dim=-1) == targets).sum().item())
        recon_correct += int((recon_logits.argmax(dim=-1) == targets).sum().item())

        p_orig = F.softmax(orig_logits.float(), dim=-1)
        log_p_orig = F.log_softmax(orig_logits.float(), dim=-1)
        log_p_recon = F.log_softmax(recon_logits.float(), dim=-1)
        kl = (p_orig * (log_p_orig - log_p_recon)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        total_imgs += b

    mean_x = sum_x / max(total_tokens, 1)
    total_var = max(sum_sq_x - float(total_tokens * mean_x.pow(2).sum().item()), 1e-8)
    fve = 1.0 - unexplained_var / total_var
    orig_acc = 100.0 * orig_correct / max(total_imgs, 1)
    recon_acc = 100.0 * recon_correct / max(total_imgs, 1)

    return {
        "fve": float(fve),
        "dead_frac_val": float(1.0 - seen_active.float().mean().item()),
        "teacher_orig_top1": float(orig_acc),
        "teacher_recon_top1": float(recon_acc),
        "teacher_acc_drop": float(orig_acc - recon_acc),
        "teacher_recon_kl": float(kl_sum / max(total_imgs, 1)),
    }


def _train_sae_on_buffer(
    sae: TopKSAE,
    buffer_cpu: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    sae_batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Shuffle token buffer across images & patches and run one pass of fp32 SAE updates."""
    sae.train()
    n_tok = buffer_cpu.shape[0]
    perm = torch.randperm(n_tok)
    loss_sum = 0.0
    recon_sum = 0.0
    aux_sum = 0.0
    fve_sum = 0.0
    steps = 0

    for start in range(0, n_tok, sae_batch_size):
        idx = perm[start : start + sae_batch_size]
        if idx.numel() < 16:
            continue
        x_batch = buffer_cpu[idx].to(device, non_blocking=True).float()
        out = sae(x_batch)
        optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        sae.project_decoder_grad()
        optimizer.step()
        sae.normalize_decoder()

        loss_sum += float(out["loss"].item())
        recon_sum += float(out["recon_loss"].item())
        aux_sum += float(out["aux_loss"].item())
        fve_sum += float(out["fve"].item())
        steps += 1

    denom = max(steps, 1)
    return {
        "loss": loss_sum / denom,
        "recon_loss": recon_sum / denom,
        "aux_loss": aux_sum / denom,
        "fve": fve_sum / denom,
    }


def train_sae(
    cfg: dict,
    teacher_ckpt: str,
    out_dir: str,
    seed: int = 0,
    k: Optional[int] = None,
    block_idx: Optional[int] = None,
    epochs: Optional[int] = None,
    max_wall_hours: float = 11.2,
    use_comet: bool = True,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Train TopK SAE on frozen teacher patch activations using a 0-disk streaming shuffle buffer."""
    seed_everything(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"

    sae_cfg = cfg.get("sae", {})
    blk = int(block_idx if block_idx is not None else cfg.get("block_idx", 8))
    k_active = int(k if k is not None else sae_cfg.get("k", 32))
    total_epochs = int(epochs if epochs is not None else sae_cfg.get("epochs", 10))
    sae_batch_size = int(sae_cfg.get("sae_batch_size", 4096))
    buffer_tokens = int(sae_cfg.get("buffer_tokens", 524288))
    sae_lr = float(sae_cfg.get("lr", 3e-4))

    train_loader, val_loader, _ = build_dataloaders(cfg, mode="main", seed=seed)
    teacher = create_teacher(
        arch=cfg["teacher_arch"],
        num_classes=int(cfg["num_classes"]),
        pretrained=False,
        ckpt_path=teacher_ckpt,
    ).to(dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    d_in = int(sae_cfg.get("d_in", teacher.embed_dim))
    d_latent = int(sae_cfg.get("d_latent", d_in * 8))

    sae = TopKSAE(
        d_in=d_in,
        d_latent=d_latent,
        k=k_active,
        k_aux=int(sae_cfg.get("k_aux", min(512, d_latent // 4))),
        aux_alpha=float(sae_cfg.get("aux_alpha", 1.0 / 32.0)),
    ).to(dev)

    optimizer = torch.optim.Adam(sae.parameters(), lr=sae_lr, betas=(0.9, 0.999))
    run_id = f"{cfg['dataset_name']}_sae_b{blk + 1}_k{k_active}_s{seed}"
    run_cfg = {
        **cfg,
        "block_idx": blk,
        "seed": seed,
        "sae": {
            **sae_cfg,
            "d_in": d_in,
            "d_latent": d_latent,
            "k": k_active,
            "epochs": total_epochs,
        },
    }
    logger = ExperimentLogger(run_dir=out_dir, run_id=run_id, config=run_cfg, use_comet=use_comet)
    guard = WallClockGuard(max_hours=max_wall_hours)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    b_pre_initialized = False
    global_buf_step = 0

    for epoch in range(total_epochs):
        chunks = []
        chunk_tokens = 0
        for batch in train_loader:
            images = batch[0].to(dev, non_blocking=True)
            with torch.no_grad():
                with PatchResidualHook(teacher, block_idx=blk) as hook:
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        _ = teacher(images)
                    patches = hook.patch_tokens.detach().reshape(-1, d_in)
                    chunks.append(patches.to(dtype=torch.float16, device="cpu"))
                    chunk_tokens += patches.shape[0]

            if chunk_tokens >= buffer_tokens:
                buf = torch.cat(chunks, dim=0)
                chunks.clear()
                chunk_tokens = 0
                if not b_pre_initialized:
                    sae.initialize_b_pre(buf[: min(len(buf), 32768)])
                    b_pre_initialized = True
                tr_stats = _train_sae_on_buffer(sae, buf, optimizer, sae_batch_size, dev)
                global_buf_step += 1
                logger.log({"epoch": epoch, **tr_stats}, step=global_buf_step)

        if chunks:
            buf = torch.cat(chunks, dim=0)
            chunks.clear()
            if not b_pre_initialized:
                sae.initialize_b_pre(buf[: min(len(buf), 32768)])
                b_pre_initialized = True
            tr_stats = _train_sae_on_buffer(sae, buf, optimizer, sae_batch_size, dev)
            global_buf_step += 1
            logger.log({"epoch": epoch, **tr_stats}, step=global_buf_step)

        val_clean = evaluate_sae_quality(teacher, sae, val_loader, block_idx=blk, device=dev)
        print(
            f"[SAE] Epoch {epoch + 1}/{total_epochs} | "
            f"val_FVE={val_clean['fve']:.4f} dead={val_clean['dead_frac_val']:.3f} "
            f"acc_drop={val_clean['teacher_acc_drop']:.2f}pp KL={val_clean['teacher_recon_kl']:.4f}",
            flush=True,
        )
        logger.log({f"val_{k_name}": v for k_name, v in val_clean.items()}, step=global_buf_step)

        save_checkpoint(
            str(out_path / f"sae_b{blk + 1}_k{k_active}_s{seed}.pt"),
            {
                "sae": sae.state_dict(),
                "d_in": d_in,
                "d_latent": d_latent,
                "k": k_active,
                "block_idx": blk,
                "seed": seed,
                "epoch": epoch,
                "val_clean": val_clean,
            },
        )
        if guard.should_stop():
            print(f"[SAE] WallClockGuard reached ({guard.elapsed_hours():.2f}h). Exiting cleanly.")
            break

    splitting_stats = sae.compute_feature_splitting_stats()
    val_clean = evaluate_sae_quality(teacher, sae, val_loader, block_idx=blk, device=dev)
    summary = {
        "val_clean": val_clean,
        "feature_splitting": splitting_stats,
        "fve_gate_passed": bool(val_clean["fve"] >= 0.80),
        "acc_drop_gate_passed": bool(val_clean["teacher_acc_drop"] <= 3.0),
    }
    logger.log_summary(summary)
    with open(out_path / f"sae_b{blk + 1}_k{k_active}_s{seed}_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.finish()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TopK SAE on frozen teacher patch activations.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--block-idx", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-wall-hours", type=float, default=11.2)
    parser.add_argument("--no-comet", "--no-wandb", dest="no_comet", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_sae(
        cfg=cfg,
        teacher_ckpt=args.teacher_ckpt,
        out_dir=args.out_dir,
        seed=args.seed,
        k=args.k,
        block_idx=args.block_idx,
        epochs=args.epochs,
        max_wall_hours=args.max_wall_hours,
        use_comet=not args.no_comet,
    )


if __name__ == "__main__":
    main()
