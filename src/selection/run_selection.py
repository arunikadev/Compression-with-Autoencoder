"""End-to-end CLI for Step 5: I_i computation, stratified causal ablation, G_i probe, and ranking export."""

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
import yaml

from src.data.datasets import build_dataloaders
from src.models.backbones import create_student, create_teacher
from src.models.sae import TopKSAE
from src.selection.ablation import run_stratified_causal_ablation
from src.selection.gap_probe import compute_gap_scores
from src.selection.importance import compute_importance_scores
from src.selection.ranking import build_feature_rankings, save_feature_rankings
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.seed import seed_everything


def run_selection_pipeline(
    cfg: dict,
    teacher_ckpt: str,
    sae_ckpt: str,
    baseline_student_ckpt: str,
    out_dir: str,
    block_idx: Optional[int] = None,
    freq_threshold: float = 1e-4,
    probe_epochs: int = 10,
    max_ablation_images: int = 2000,
    run_layer_misalignment_diag: bool = True,
    seed: int = 42,
    device: Optional[str] = None,
) -> dict:
    seed_everything(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    blk = int(block_idx if block_idx is not None else cfg.get("block_idx", 8))
    num_classes = int(cfg["num_classes"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    teacher = create_teacher(cfg["teacher_arch"], num_classes=num_classes, pretrained=False, ckpt_path=teacher_ckpt)
    sae_state = load_checkpoint(sae_ckpt, map_location="cpu")
    sae = TopKSAE(d_in=int(sae_state["d_in"]), d_latent=int(sae_state["d_latent"]), k=int(sae_state["k"]))
    sae.load_state_dict(sae_state["sae"])

    stu_state = load_checkpoint(baseline_student_ckpt, map_location="cpu")
    student = create_student(stu_state.get("arch", cfg["student_arch"]), num_classes=num_classes, pretrained=False)
    student.load_state_dict(stu_state["model"])

    # Clean train loader for attribution & ablation; probe loaders for G_i
    train_clean_loader, _, _ = build_dataloaders(cfg, mode="main", seed=seed, train_eval_aug=True)
    probe_train_loader, probe_val_loader, _ = build_dataloaders(cfg, mode="probe", seed=seed)

    print("[Selection 1/4] Computing I_global, I_cls, and activation stats...", flush=True)
    imp_res = compute_importance_scores(
        teacher=teacher,
        sae=sae,
        dataloader=train_clean_loader,
        block_idx=blk,
        num_classes=num_classes,
        device=dev,
    )
    alive_mask = imp_res["p_hat"] >= freq_threshold
    alive_indices = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)

    print(f"[Selection 2/4] Running stratified 100-feature causal ablation ({int(alive_mask.sum())} alive)...", flush=True)
    ablation_res = run_stratified_causal_ablation(
        teacher=teacher,
        sae=sae,
        dataloader=train_clean_loader,
        i_scores=imp_res["I_global"],
        alive_mask=alive_mask,
        block_idx=blk,
        max_images=max_ablation_images,
        device=dev,
        seed=seed,
    )
    print(
        f"[Ablation] Spearman rho={ablation_res['spearman_rho']:.4f} "
        f"(p={ablation_res['spearman_pvalue']:.2e}, pass={ablation_res['passed_sanity_0.6']})",
        flush=True,
    )

    print(f"[Selection 3/4] Training aligned hurdle probe on student block {blk + 1} for G_i...", flush=True)
    gap_res = compute_gap_scores(
        student=student,
        teacher=teacher,
        sae=sae,
        train_probe_loader=probe_train_loader,
        val_probe_loader=probe_val_loader,
        stats=imp_res,
        alive_indices=alive_indices,
        student_block_idx=blk,
        teacher_block_idx=blk,
        epochs=probe_epochs,
        device=dev,
    )
    print(f"[Gap Probe] Mean skill (1 - G)={float(gap_res['skill_score_mean'].item()):.4f}", flush=True)

    diag_layers = {}
    if run_layer_misalignment_diag and blk == 8:
        for alt_blk in (9, 10):  # blocks 10 & 11 (0-indexed)
            alt_gap = compute_gap_scores(
                student=student,
                teacher=teacher,
                sae=sae,
                train_probe_loader=probe_train_loader,
                val_probe_loader=probe_val_loader,
                stats=imp_res,
                alive_indices=alive_indices,
                student_block_idx=alt_blk,
                teacher_block_idx=blk,
                epochs=max(5, probe_epochs // 2),
                device=dev,
            )
            diag_layers[f"block_{alt_blk + 1}_mean_skill"] = float(alt_gap["skill_score_mean"].item())

    print("[Selection 4/4] Building rank-percentile S_i = pct(I)*pct(G), Jaccard, and freq-matched random...", flush=True)
    rankings = build_feature_rankings(
        i_global=imp_res["I_global"],
        i_cls=imp_res["I_cls"],
        g_scores=gap_res["G_full"],
        p_hat=imp_res["p_hat"],
        freq_threshold=freq_threshold,
        seed=seed,
    )
    save_feature_rankings(rankings, str(out_path / "selections.json"))

    save_checkpoint(
        str(out_path / "selection_tensors.pt"),
        {
            **imp_res,
            "G_full": gap_res["G_full"],
            "L_probe_alive": gap_res["L_probe_alive"],
            "L_null_alive": gap_res["L_null_alive"],
            "auroc_alive": gap_res["auroc_alive"],
            "auprc_alive": gap_res["auprc_alive"],
            "cond_r2_alive": gap_res["cond_r2_alive"],
        },
    )

    report = {
        "block_idx": blk,
        "num_alive": rankings["num_alive"],
        "ablation": {
            "spearman_rho": ablation_res["spearman_rho"],
            "spearman_pvalue": ablation_res["spearman_pvalue"],
            "passed_sanity_0.6": ablation_res["passed_sanity_0.6"],
        },
        "gap_probe_mean_skill": float(gap_res["skill_score_mean"].item()),
        "layer_misalignment_diag": diag_layers,
        "jaccard_overlap": rankings["jaccard_overlap"],
    }
    with open(out_path / "selection_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(out_path / "ablation_details.json", "w", encoding="utf-8") as f:
        json.dump(ablation_res, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full SAE feature selection & causal verification pipeline.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--sae-ckpt", type=str, required=True)
    parser.add_argument("--baseline-student-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--block-idx", type=int, default=None)
    parser.add_argument("--freq-threshold", type=float, default=1e-4)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--max-ablation-images", type=int, default=2000)
    parser.add_argument("--skip-layer-diag", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_selection_pipeline(
        cfg=cfg,
        teacher_ckpt=args.teacher_ckpt,
        sae_ckpt=args.sae_ckpt,
        baseline_student_ckpt=args.baseline_student_ckpt,
        out_dir=args.out_dir,
        block_idx=args.block_idx,
        freq_threshold=args.freq_threshold,
        probe_epochs=args.probe_epochs,
        max_ablation_images=args.max_ablation_images,
        run_layer_misalignment_diag=not args.skip_layer_diag,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
