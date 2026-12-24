from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.hooks import PatchResidualHook
from src.models.sae import TopKSAE


def compute_importance_dense_batch(
    teacher: nn.Module,
    sae: TopKSAE,
    images: torch.Tensor,
    block_idx: int = 8,
) -> torch.Tensor:
    """Reference dense computation of per-image attribution a_i(x) for unit testing sparse gather.

    a_i(x) = | sum_p z_i(x, p) * (grad_{h(p)} log p_c(x) . W_dec[:, i]) |
    """
    teacher.eval()
    sae.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    with PatchResidualHook(teacher, block_idx=block_idx, retain_grad=True, detach_for_grad=True) as hook:
        logits = teacher(images)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        pred_c = logits.argmax(dim=-1)
        sel_lp = log_probs[torch.arange(images.size(0), device=images.device), pred_c]
        sel_lp.sum().backward()
        grad_h = hook.patch_tokens.grad.float()  # (B, P, D)
        h_det = hook.patch_tokens.detach().float()  # (B, P, D)

    with torch.no_grad():
        z_dense = sae.encode_dense_subset(h_det, selected_indices=None)  # (B, P, d_latent)
        grad_z = grad_h @ sae.W_dec.float()  # (B, P, d_latent)
        a_img = (z_dense * grad_z).sum(dim=1).abs()  # (B, d_latent)
    return a_img


def compute_importance_scores(
    teacher: nn.Module,
    sae: TopKSAE,
    dataloader: DataLoader,
    block_idx: int = 8,
    num_classes: int = 100,
    device: str = "cuda",
    max_batches: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Compute I_global, I_cls (class-specialist diagnostic), and streaming activation stats.

    Uses fast sparse-gather over the k active SAE features per patch (~50x faster than dense).
    """
    dev = torch.device(device)
    teacher.eval().to(dev)
    sae.eval().to(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in sae.parameters():
        p.requires_grad_(False)

    d_latent = sae.d_latent
    w_t = sae.W_dec.float().T.to(dev)  # (d_latent, D)

    sum_a_global = torch.zeros(d_latent, device=dev, dtype=torch.float64)
    total_images = 0

    sum_a_cls = torch.zeros(num_classes, d_latent, device=dev, dtype=torch.float64)
    count_cls = torch.zeros(num_classes, device=dev, dtype=torch.float64)

    pos_count = torch.zeros(d_latent, device=dev, dtype=torch.float64)
    pos_sum = torch.zeros(d_latent, device=dev, dtype=torch.float64)
    pos_sq_sum = torch.zeros(d_latent, device=dev, dtype=torch.float64)
    total_patches = 0

    use_amp = dev.type == "cuda"

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images, labels = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
        b = images.size(0)

        with PatchResidualHook(teacher, block_idx=block_idx, retain_grad=True, detach_for_grad=True) as hook:
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = teacher(images)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            pred_c = logits.argmax(dim=-1)
            sel_lp = log_probs[torch.arange(b, device=dev), pred_c]
            sel_lp.sum().backward()

            grad_h = hook.patch_tokens.grad.float()  # (B, P, D)
            h_det = hook.patch_tokens.detach().float()  # (B, P, D)

        with torch.no_grad():
            topk_vals, topk_idx, _ = sae.encode(h_det)  # (B, P, k)
            w_gathered = w_t[topk_idx]  # (B, P, k, D)
            dot = (grad_h.unsqueeze(2) * w_gathered).sum(dim=-1)  # (B, P, k)
            contrib = topk_vals * dot  # (B, P, k)

            signed_attr = torch.zeros(b, d_latent, device=dev, dtype=torch.float32)
            signed_attr.scatter_add_(1, topk_idx.reshape(b, -1), contrib.reshape(b, -1))
            a_img = signed_attr.abs()  # (B, d_latent)

            sum_a_global += a_img.sum(dim=0).double()
            total_images += b

            # Per-class accumulation for class-specialist importance I_cls
            for cls_id in labels.unique():
                c_int = int(cls_id.item())
                if 0 <= c_int < num_classes:
                    mask = labels == cls_id
                    sum_a_cls[c_int] += a_img[mask].sum(dim=0).double()
                    count_cls[c_int] += float(mask.sum().item())

            # Streaming activation statistics (only active entries z > 0)
            flat_vals = topk_vals.reshape(-1)
            flat_idx = topk_idx.reshape(-1)
            act_mask = flat_vals > 0.0
            if act_mask.any():
                act_vals = flat_vals[act_mask].double()
                act_idx = flat_idx[act_mask]
                pos_count.scatter_add_(0, act_idx, torch.ones_like(act_vals))
                pos_sum.scatter_add_(0, act_idx, act_vals)
                pos_sq_sum.scatter_add_(0, act_idx, act_vals.pow(2))
            total_patches += h_det.shape[0] * h_det.shape[1]

    i_global = (sum_a_global / max(total_images, 1)).float().cpu()

    valid_cls = count_cls > 0
    if valid_cls.any():
        cls_means = torch.zeros_like(sum_a_cls)
        cls_means[valid_cls] = sum_a_cls[valid_cls] / count_cls[valid_cls].unsqueeze(1)
        i_cls = cls_means[valid_cls].max(dim=0).values.float().cpu()
    else:
        i_cls = i_global.clone()

    p_hat = (pos_count / max(total_patches, 1)).float().cpu()
    denom = pos_count.clamp_min(1.0)
    mean_pos = (pos_sum / denom).float().cpu()
    var_pos = (pos_sq_sum / denom - (pos_sum / denom).pow(2)).clamp_min(1e-8)
    sigma = torch.where(pos_count > 1, var_pos.sqrt(), torch.ones_like(var_pos)).float().cpu()
    mean_pos_norm = (mean_pos / sigma.clamp_min(1e-6)).float().cpu()

    return {
        "I_global": i_global,
        "I_cls": i_cls,
        "p_hat": p_hat,
        "mean_pos": mean_pos,
        "sigma": sigma,
        "mean_pos_norm": mean_pos_norm,
        "total_images": torch.tensor(total_images),
        "total_patches": torch.tensor(total_patches),
    }
