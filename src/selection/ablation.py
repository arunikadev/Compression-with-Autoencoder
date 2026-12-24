from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.backbones import forward_from_block
from src.models.hooks import PatchResidualHook
from src.models.sae import TopKSAE


def _select_stratified_features(
    i_scores: torch.Tensor,
    alive_mask: torch.Tensor,
    n_top: int = 40,
    n_mid: int = 30,
    n_low: int = 30,
    seed: int = 42,
) -> List[int]:
    """Select stratified feature indices (top, middle, low/random) to prevent range restriction."""
    alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1).cpu().numpy()
    if len(alive_idx) == 0:
        raise ValueError("No alive features available for causal ablation.")

    order = alive_idx[np.argsort(-i_scores[alive_idx].cpu().numpy())]
    total_want = min(len(order), n_top + n_mid + n_low)
    if total_want <= 6:
        return [int(x) for x in order[:total_want]]

    n_top_eff = min(n_top, max(1, total_want // 2))
    rem = total_want - n_top_eff
    n_mid_eff = min(n_mid, rem // 2)
    n_low_eff = rem - n_mid_eff

    top_feats = list(order[:n_top_eff])
    rest = order[n_top_eff:]
    mid_split = len(rest) // 2
    mid_pool = rest[:max(mid_split, n_mid_eff)]
    low_pool = rest[max(mid_split, n_mid_eff):]

    rng = np.random.default_rng(seed)
    mid_feats = list(rng.choice(mid_pool, size=min(n_mid_eff, len(mid_pool)), replace=False)) if len(mid_pool) else []
    low_feats = list(rng.choice(low_pool, size=min(n_low_eff, len(low_pool)), replace=False)) if len(low_pool) else []

    chosen = []
    seen = set()
    for f in top_feats + mid_feats + low_feats:
        fi = int(f)
        if fi not in seen:
            seen.add(fi)
            chosen.append(fi)
    return chosen


@torch.no_grad()
def run_stratified_causal_ablation(
    teacher: nn.Module,
    sae: TopKSAE,
    dataloader: DataLoader,
    i_scores: torch.Tensor,
    alive_mask: torch.Tensor,
    block_idx: int = 8,
    n_top: int = 40,
    n_mid: int = 30,
    n_low: int = 30,
    max_images: int = 2000,
    device: str = "cuda",
    seed: int = 42,
) -> Dict[str, object]:
    """Verify I_i causally via single-feature ablation while preserving SAE reconstruction error.

    Caches blocks `0..block_idx` per batch so ablation loops only traverse `blocks[block_idx+1:]`.
    """
    dev = torch.device(device)
    teacher.eval().to(dev)
    sae.eval().to(dev)
    use_amp = dev.type == "cuda"

    feat_indices = _select_stratified_features(
        i_scores=i_scores,
        alive_mask=alive_mask,
        n_top=n_top,
        n_mid=n_mid,
        n_low=n_low,
        seed=seed,
    )
    feat_tensor = torch.tensor(feat_indices, device=dev, dtype=torch.long)
    n_feats = len(feat_indices)

    delta_logp_sum = torch.zeros(n_feats, device=dev, dtype=torch.float64)
    delta_kl_sum = torch.zeros(n_feats, device=dev, dtype=torch.float64)
    total_images = 0

    w_dec_sub = sae.W_dec.float().to(dev).index_select(1, feat_tensor)  # (D, n_feats)

    for batch in dataloader:
        if total_images >= max_images:
            break
        images = batch[0].to(dev, non_blocking=True)
        rem = max_images - total_images
        if images.size(0) > rem:
            images = images[:rem]
        b = images.size(0)

        # Run blocks 0..block_idx ONCE per batch
        with PatchResidualHook(teacher, block_idx=block_idx) as hook:
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                base_logits = teacher(images)
            full_tokens = hook.full_tokens.detach()  # (B, 1+P, D)
            patch_tokens = hook.patch_tokens.detach()  # (B, P, D)

        base_logp = F.log_softmax(base_logits.float(), dim=-1)
        base_probs = base_logp.exp()
        pred_c = base_logits.argmax(dim=-1)
        base_sel_lp = base_logp[torch.arange(b, device=dev), pred_c]

        # Extract activations for the 100 candidate features
        z_sub = sae.encode_dense_subset(patch_tokens, selected_indices=feat_tensor)  # (B, P, n_feats)
        cls_tok = full_tokens[:, :1, :]
        orig_dtype = full_tokens.dtype

        for local_idx in range(n_feats):
            z_f = z_sub[:, :, local_idx]  # (B, P)
            if not (z_f > 0).any():
                continue
            w_col = w_dec_sub[:, local_idx]  # (D,)
            # Preserve SAE reconstruction error: h_ablate = h - z_i * W_dec[:, i]
            patched = (patch_tokens.float() - z_f.unsqueeze(-1) * w_col.view(1, 1, -1)).to(orig_dtype)
            full_abl = torch.cat([cls_tok, patched], dim=1)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                abl_logits = forward_from_block(teacher, full_abl, start_block_idx=block_idx + 1)

            abl_logp = F.log_softmax(abl_logits.float(), dim=-1)
            abl_sel_lp = abl_logp[torch.arange(b, device=dev), pred_c]
            delta_logp_sum[local_idx] += (base_sel_lp - abl_sel_lp).abs().sum().double()
            kl = (base_probs * (base_logp - abl_logp)).sum(dim=-1)
            delta_kl_sum[local_idx] += kl.sum().double()

        total_images += b

    mean_delta_logp = (delta_logp_sum / max(total_images, 1)).cpu().numpy()
    mean_delta_kl = (delta_kl_sum / max(total_images, 1)).cpu().numpy()
    i_vals = i_scores[feat_indices].cpu().numpy()

    if np.std(i_vals) < 1e-12 or np.std(mean_delta_logp) < 1e-12:
        rho, pval = 0.0, 1.0
    else:
        res = spearmanr(i_vals, mean_delta_logp)
        rho = float(res.statistic) if hasattr(res, "statistic") else float(res[0])
        pval = float(res.pvalue) if hasattr(res, "pvalue") else float(res[1])

    return {
        "spearman_rho": rho,
        "spearman_pvalue": pval,
        "passed_sanity_0.6": bool(rho >= 0.60),
        "num_features_tested": n_feats,
        "num_images_evaluated": total_images,
        "feature_indices": feat_indices,
        "I_values": [float(v) for v in i_vals],
        "mean_abs_delta_logp": [float(v) for v in mean_delta_logp],
        "mean_delta_kl": [float(v) for v in mean_delta_kl],
    }
