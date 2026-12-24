import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
import torch


def _rank_percentile(values: np.ndarray) -> np.ndarray:
    """Rank-percentile normalization in (0, 1] with average tie-handling."""
    if len(values) == 0:
        return values.astype(np.float64)
    return rankdata(values, method="average") / float(len(values))


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    union = len(sa | sb)
    return float(len(sa & sb)) / float(union) if union > 0 else 1.0


def _sample_frequency_matched_random(
    alive_indices: np.ndarray,
    log_freq: np.ndarray,
    target_indices: Sequence[int],
    num_bins: int = 20,
    seed: int = 42,
) -> Tuple[List[int], Dict[str, object]]:
    """Sample a random subset with exact per-frequency-bin counts matching `target_indices`."""
    n_alive = len(alive_indices)
    k_target = len(target_indices)
    if k_target >= n_alive:
        return [int(i) for i in alive_indices], {"num_bins": 1, "bin_counts_exact_match": True}

    eff_bins = min(num_bins, max(1, n_alive // 2))
    quantiles = np.linspace(0.0, 1.0, eff_bins + 1)
    edges = np.quantile(log_freq, quantiles)
    # Deduplicate edges safely if many frequencies tie
    edges = np.unique(edges)
    if len(edges) <= 2:
        bin_ids = np.zeros(n_alive, dtype=np.int64)
    else:
        bin_ids = np.digitize(log_freq, edges[1:-1], right=True)

    idx_to_pos = {int(f_idx): pos for pos, f_idx in enumerate(alive_indices)}
    target_positions = [idx_to_pos[int(f)] for f in target_indices]

    rng = np.random.default_rng(seed)
    sampled_global: List[int] = []
    target_bin_counts: Dict[int, int] = {}
    sampled_bin_counts: Dict[int, int] = {}

    unique_bins = np.unique(bin_ids)
    for b in unique_bins:
        b_int = int(b)
        pool_pos = np.where(bin_ids == b_int)[0]
        cnt = sum(1 for p in target_positions if bin_ids[p] == b_int)
        target_bin_counts[b_int] = cnt
        if cnt > 0:
            picked_pos = rng.choice(pool_pos, size=cnt, replace=False)
            sampled_global.extend(int(alive_indices[p]) for p in picked_pos)
            sampled_bin_counts[b_int] = len(picked_pos)
        else:
            sampled_bin_counts[b_int] = 0

    sampled_global.sort()
    return sampled_global, {
        "num_bins": int(len(unique_bins)),
        "target_bin_counts": target_bin_counts,
        "sampled_bin_counts": sampled_bin_counts,
        "bin_counts_exact_match": target_bin_counts == sampled_bin_counts,
    }


def build_feature_rankings(
    i_global: torch.Tensor,
    i_cls: torch.Tensor,
    g_scores: torch.Tensor,
    p_hat: torch.Tensor,
    freq_threshold: float = 1e-4,
    k_fracs: Sequence[float] = (0.05, 0.10, 0.25, 1.0),
    num_freq_bins: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """Filter rare/dead features, compute percentile S_i = pct(I_i) * pct(G_i), Jaccard overlap, and selections."""
    p_np = p_hat.detach().cpu().numpy().astype(np.float64)
    i_np = i_global.detach().cpu().numpy().astype(np.float64)
    icls_np = i_cls.detach().cpu().numpy().astype(np.float64)
    g_np = g_scores.detach().cpu().numpy().astype(np.float64)

    alive_mask = p_np >= freq_threshold
    alive_idx = np.where(alive_mask)[0]
    if len(alive_idx) == 0:
        raise ValueError(f"No features pass freq_threshold={freq_threshold}.")

    i_alive = i_np[alive_idx]
    icls_alive = icls_np[alive_idx]
    g_alive = g_np[alive_idx]
    p_alive = p_np[alive_idx]
    log_p_alive = np.log(np.maximum(p_alive, 1e-12))

    pct_i = _rank_percentile(i_alive)
    pct_icls = _rank_percentile(icls_alive)
    pct_g = _rank_percentile(g_alive)

    scores_map = {
        "frequency": p_alive,
        "I_only": i_alive,
        "G_only": g_alive,
        "I_x_G_pct": pct_i * pct_g,
        "I_x_G_raw": i_alive * g_alive,
        "I_cls_x_G_pct": pct_icls * pct_g,
    }

    selections: Dict[str, Dict[str, List[int]]] = {}
    freq_match_reports: Dict[str, Dict[str, object]] = {}

    for k_frac in k_fracs:
        k_key = f"k_{int(round(k_frac * 100))}"
        n_select = len(alive_idx) if k_frac >= 1.0 else max(1, int(round(len(alive_idx) * k_frac)))
        sel_for_k: Dict[str, List[int]] = {}
        for name, sc in scores_map.items():
            top_local = np.argsort(-sc)[:n_select]
            sel_for_k[name] = sorted(int(alive_idx[p]) for p in top_local)

        rand_freq, match_info = _sample_frequency_matched_random(
            alive_indices=alive_idx,
            log_freq=log_p_alive,
            target_indices=sel_for_k["I_x_G_pct"],
            num_bins=num_freq_bins,
            seed=seed + int(round(k_frac * 1000)),
        )
        sel_for_k["freq_matched_random"] = rand_freq
        selections[k_key] = sel_for_k
        freq_match_reports[k_key] = match_info

    # Compute top-10% (or closest available K) Jaccard overlap diagnostics
    ref_k = "k_10" if "k_10" in selections else list(selections.keys())[0]
    ref_methods = ["frequency", "I_only", "G_only", "I_x_G_pct", "I_x_G_raw", "I_cls_x_G_pct", "freq_matched_random"]
    jaccard_matrix: Dict[str, Dict[str, float]] = {}
    for m1 in ref_methods:
        jaccard_matrix[m1] = {
            m2: round(_jaccard(selections[ref_k][m1], selections[ref_k][m2]), 4) for m2 in ref_methods
        }

    return {
        "d_latent": int(len(p_np)),
        "freq_threshold": float(freq_threshold),
        "num_alive": int(len(alive_idx)),
        "alive_indices": [int(i) for i in alive_idx],
        "jaccard_reference_k": ref_k,
        "jaccard_overlap": jaccard_matrix,
        "freq_match_reports": freq_match_reports,
        "selections": selections,
    }


def save_feature_rankings(rankings: Dict[str, object], out_path: str) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rankings, f, indent=2)
