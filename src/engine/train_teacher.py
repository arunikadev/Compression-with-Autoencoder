import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.datasets import build_dataloaders
from src.losses.kd import compute_ce_loss
from src.models.backbones import create_teacher
from src.utils.checkpoint import WallClockGuard, load_checkpoint, save_checkpoint
from src.utils.seed import capture_rng_state, restore_rng_state, seed_everything
from src.utils.comet_logger import ExperimentLogger


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    use_amp = device.type == "cuda"
    for batch in loader:
        images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss = compute_ce_loss(logits, targets)
        preds = logits.argmax(dim=-1)
        correct += int((preds == targets).sum().item())
        total += int(targets.size(0))
        loss_sum += float(loss.item()) * int(targets.size(0))
    return {
        "top1": 100.0 * correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
    }


def train_teacher(
    cfg: dict,
    out_dir: str,
    seed: int = 42,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    resume_path: Optional[str] = None,
    max_wall_hours: float = 11.2,
    use_comet: bool = True,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Fine-tune pretrained ViT-B/16 teacher on train split, select best on val, then freeze."""
    seed_everything(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"

    total_epochs = int(epochs if epochs is not None else cfg.get("teacher_epochs", 15))
    base_lr = float(lr if lr is not None else cfg.get("teacher_lr", 1e-4))
    wd = float(cfg.get("weight_decay", 0.05))

    train_loader, val_loader, test_loader = build_dataloaders(cfg, mode="main", seed=seed)
    model = create_teacher(
        arch=cfg["teacher_arch"],
        num_classes=int(cfg["num_classes"]),
        pretrained=True,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_acc = -1.0
    if resume_path and Path(resume_path).exists():
        ckpt = load_checkpoint(resume_path)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if use_amp and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        restore_rng_state(ckpt.get("rng_state", {}))

    run_id = f"{cfg['dataset_name']}_teacher_s{seed}"
    logger = ExperimentLogger(run_dir=out_dir, run_id=run_id, config=cfg, use_comet=use_comet)
    guard = WallClockGuard(max_hours=max_wall_hours)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, total_epochs):
        model.train()
        tr_loss_sum = 0.0
        tr_total = 0
        for batch in train_loader:
            images, targets = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = compute_ce_loss(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * images.size(0)
            tr_total += images.size(0)

        scheduler.step()
        val_metrics = evaluate_accuracy(model, val_loader, dev)
        metrics = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(tr_total, 1),
            "val_top1": val_metrics["top1"],
            "val_loss": val_metrics["loss"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        logger.log(metrics, step=epoch)
        print(
            f"[Teacher] Epoch {epoch + 1}/{total_epochs} | "
            f"train_loss={metrics['train_loss']:.4f} val_top1={metrics['val_top1']:.2f}%",
            flush=True,
        )

        if val_metrics["top1"] > best_val_acc:
            best_val_acc = val_metrics["top1"]
            save_checkpoint(
                str(out_path / "best_teacher.pt"),
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_top1": best_val_acc,
                    "arch": cfg["teacher_arch"],
                    "num_classes": int(cfg["num_classes"]),
                },
            )

        save_checkpoint(
            str(out_path / "last_ckpt.pt"),
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "rng_state": capture_rng_state(),
            },
        )

        if guard.should_stop():
            print(f"[Teacher] WallClockGuard reached ({guard.elapsed_hours():.2f}h). Exiting cleanly.")
            break

    # Load best checkpoint and report test accuracy
    best_ckpt = load_checkpoint(str(out_path / "best_teacher.pt"))
    model.load_state_dict(best_ckpt["model"])
    test_metrics = evaluate_accuracy(model, test_loader, dev) if test_loader is not None else {"top1": 0.0, "loss": 0.0}
    summary = {
        "best_val_top1": best_val_acc,
        "test_top1": test_metrics["top1"],
        "test_loss": test_metrics["loss"],
    }
    logger.log_summary(summary)
    with open(out_path / "teacher_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.finish()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ViT-B/16 teacher on dataset train split.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-wall-hours", type=float, default=11.2)
    parser.add_argument("--no-comet", "--no-wandb", dest="no_comet", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_teacher(
        cfg=cfg,
        out_dir=args.out_dir,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        resume_path=args.resume,
        max_wall_hours=args.max_wall_hours,
        use_comet=not args.no_comet,
    )


if __name__ == "__main__":
    main()
