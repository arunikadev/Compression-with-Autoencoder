from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.losses.sae_hurdle import HurdleLossAccumulator, SAEHurdleLoss
from src.models.hooks import PatchResidualHook
from src.models.projectors import SAEHurdleMLPProjector, SAEHurdleProjector
from src.models.sae import TopKSAE


def _compute_probe_diagnostics(
    a_samples: np.ndarray,
    m_samples: np.ndarray,
    z_samples: np.ndarray,
    sigma_np: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute per-feature AUROC, AUPRC, and conditional R^2 (on z > 0) for diagnostics."""
    k = z_samples.shape[1]
    auroc = np.full(k, np.nan, dtype=np.float32)
    auprc = np.full(k, np.nan, dtype=np.float32)
    cond_r2 = np.full(k, np.nan, dtype=np.float32)

    for i in range(k):
        y_bin = (z_samples[:, i] > 0.0).astype(np.int32)
        n_pos = int(y_bin.sum())
        if 0 < n_pos < len(y_bin):
            scores = a_samples[:, i]
            try:
                auroc[i] = float(roc_auc_score(y_bin, scores))
                auprc[i] = float(average_precision_score(y_bin, scores))
            except ValueError:
                pass
        if n_pos >= 3:
            pos_mask = z_samples[:, i] > 0.0
            y_true = z_samples[pos_mask, i] / max(float(sigma_np[i]), 1e-6)
            y_pred = m_samples[pos_mask, i]
            ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
            if ss_tot > 1e-10:
                ss_res = float(np.sum((y_true - y_pred) ** 2))
                cond_r2[i] = float(1.0 - ss_res / ss_tot)
    return {"auroc": auroc, "auprc": auprc, "cond_r2": cond_r2}


def compute_gap_scores(
    student: nn.Module,
    teacher: nn.Module,
    sae: TopKSAE,
    train_probe_loader: DataLoader,
    val_probe_loader: DataLoader,
    stats: Dict[str, torch.Tensor],
    alive_indices: torch.Tensor,
    student_block_idx: int = 8,
    teacher_block_idx: int = 8,
    epochs: int = 10,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    projector_type: str = "linear",
    mlp_hidden_dim: int = 512,
    w_max: float = 20.0,
    tau: float = 4.0,
    huber_delta: float = 1.0,
    lambda_mag: float = 1.0,
    max_diag_patches: int = 32768,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Measure student representation gap G_i aligned with SAEHurdleLoss (v2 Section 5.2).

    G_i = clip(L_SAE_probe_i / L_SAE_null_i, 0, 1)
    """
    dev = torch.device(device)
    student.eval().to(dev)
    teacher.eval().to(dev)
    sae.eval().to(dev)
    for m in (student, teacher, sae):
        for p in m.parameters():
            p.requires_grad_(False)

    alive_idx = alive_indices.long().to(dev)
    num_alive = int(alive_idx.numel())

    p_hat_sub = stats["p_hat"].index_select(0, alive_indices.long()).to(dev)
    sigma_sub = stats["sigma"].index_select(0, alive_indices.long()).to(dev)
    mean_pos_norm_sub = stats["mean_pos_norm"].index_select(0, alive_indices.long()).to(dev)

    d_student = int(student.embed_dim)
    if projector_type == "mlp":
        probe: nn.Module = SAEHurdleMLPProjector(d_student, num_alive, hidden_dim=mlp_hidden_dim).to(dev)
    else:
        probe = SAEHurdleProjector(d_student, num_alive).to(dev)

    criterion = SAEHurdleLoss(
        p_hat=p_hat_sub,
        sigma=sigma_sub,
        w_max=w_max,
        tau=tau,
        huber_delta=huber_delta,
        lambda_mag=lambda_mag,
    ).to(dev)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = dev.type == "cuda"

    # 1. Train aligned two-part probe on train_probe split
    probe.train()
    for _ in range(epochs):
        for batch in train_probe_loader:
            images = batch[0].to(dev, non_blocking=True)
            with torch.no_grad():
                with PatchResidualHook(teacher, block_idx=teacher_block_idx) as t_hook:
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        _ = teacher(images)
                    t_patches = t_hook.patch_tokens
                z_sub = sae.encode_dense_subset(t_patches, selected_indices=alive_idx)

                with PatchResidualHook(student, block_idx=student_block_idx) as s_hook:
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        _ = student(images)
                    s_patches = s_hook.patch_tokens.float()

            a_hat, m_hat = probe(s_patches)
            loss, _ = criterion(a_hat, m_hat, z_sub)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # 2. Evaluate full-split L_probe vs constant null predictor L_null on val_probe
    probe.eval()
    probe_acc = HurdleLossAccumulator(criterion, device=dev)
    null_acc = HurdleLossAccumulator(criterion, device=dev)

    p_c = criterion.p_hat
    a_null_vec = torch.log((criterion.w_i * p_c) / (1.0 - p_c))  # (K,)
    m_null_vec = mean_pos_norm_sub.float()  # (K,)

    diag_a, diag_m, diag_z = [], [], []
    diag_count = 0

    with torch.no_grad():
        for batch in val_probe_loader:
            images = batch[0].to(dev, non_blocking=True)
            with PatchResidualHook(teacher, block_idx=teacher_block_idx) as t_hook:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    _ = teacher(images)
                t_patches = t_hook.patch_tokens
            z_sub = sae.encode_dense_subset(t_patches, selected_indices=alive_idx)

            with PatchResidualHook(student, block_idx=student_block_idx) as s_hook:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    _ = student(images)
                s_patches = s_hook.patch_tokens.float()

            a_hat, m_hat = probe(s_patches)
            probe_acc.update(a_hat, m_hat, z_sub)

            flat_n = z_sub.shape[0] * z_sub.shape[1]
            a_null = a_null_vec.unsqueeze(0).expand(flat_n, num_alive)
            m_null = m_null_vec.unsqueeze(0).expand(flat_n, num_alive)
            null_acc.update(a_null, m_null, z_sub)

            if diag_count < max_diag_patches:
                take = min(flat_n, max_diag_patches - diag_count)
                diag_a.append(a_hat.reshape(-1, num_alive)[:take].cpu().numpy())
                diag_m.append(m_hat.reshape(-1, num_alive)[:take].cpu().numpy())
                diag_z.append(z_sub.reshape(-1, num_alive)[:take].cpu().numpy())
                diag_count += take

    probe_res = probe_acc.compute()
    null_res = null_acc.compute()

    l_probe = probe_res["loss_per_feat"]
    l_null = null_res["loss_per_feat"].clamp_min(1e-8)
    g_alive = torch.clamp(l_probe / l_null, 0.0, 1.0)

    # Scatter back to full d_latent vector (dead/filtered features default to G = 1.0)
    d_latent = sae.d_latent
    g_full = torch.ones(d_latent, dtype=torch.float32)
    g_full[alive_indices.long().cpu()] = g_alive.cpu()

    diag = _compute_probe_diagnostics(
        a_samples=np.concatenate(diag_a, axis=0) if diag_a else np.zeros((0, num_alive), dtype=np.float32),
        m_samples=np.concatenate(diag_m, axis=0) if diag_m else np.zeros((0, num_alive), dtype=np.float32),
        z_samples=np.concatenate(diag_z, axis=0) if diag_z else np.zeros((0, num_alive), dtype=np.float32),
        sigma_np=sigma_sub.cpu().numpy(),
    )

    return {
        "G_full": g_full,
        "G_alive": g_alive.cpu(),
        "alive_indices": alive_indices.long().cpu(),
        "L_probe_alive": l_probe.cpu(),
        "L_null_alive": l_null.cpu(),
        "skill_score_mean": torch.tensor(float((1.0 - g_alive).mean().item())),
        "auroc_alive": torch.from_numpy(diag["auroc"]),
        "auprc_alive": torch.from_numpy(diag["auprc"]),
        "cond_r2_alive": torch.from_numpy(diag["cond_r2"]),
    }
