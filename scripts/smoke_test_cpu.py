"""Fast comprehensive CPU smoke test verifying all 8 core invariants before running on Kaggle."""

import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.corruptions import CORRUPTION_NAMES, apply_corruption
from src.data.datasets import ImageNet100ShardedDataset
from src.data.splits import generate_and_save_splits, select_imagenet30_synsets
from src.engine.stats import compare_methods_stats
from src.engine.train_student import train_student
from src.losses.sae_hurdle import HurdleLossAccumulator, SAEHurdleLoss, compute_null_hurdle_loss_per_feat
from src.models.backbones import TinyTestViT
from src.models.hooks import PatchResidualHook
from src.models.sae import TopKSAE
from src.selection.ablation import run_stratified_causal_ablation
from src.selection.gap_probe import compute_gap_scores
from src.selection.importance import compute_importance_dense_batch, compute_importance_scores
from src.selection.ranking import build_feature_rankings
from src.utils.seed import seed_everything


def _create_dummy_sharded_imagenet(root: Path, n_classes: int = 10, imgs_per_cls: int = 6) -> None:
    """Create a realistic dummy `ambityga/imagenet100` layout with train.X1..train.X4, val.X, Labels.json."""
    synsets = [f"n{10000000 + i:08d}" for i in range(n_classes)]
    labels_map = {s: f"class_{i}" for i, s in enumerate(synsets)}
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "Labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_map, f)

    rng = np.random.default_rng(0)
    for cls_idx, syn in enumerate(synsets):
        shard_id = (cls_idx % 4) + 1
        train_dir = root / f"train.X{shard_id}" / syn
        val_dir = root / "val.X" / syn
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)
        for j in range(imgs_per_cls):
            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr).save(train_dir / f"img_{j:03d}.JPEG")
        for j in range(2):
            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr).save(val_dir / f"val_{j:03d}.JPEG")


def test_1_sharded_dataset_and_splits(tmp_dir: Path) -> None:
    root = tmp_dir / "dummy_imagenet"
    _create_dummy_sharded_imagenet(root, n_classes=10, imgs_per_cls=10)

    ds_tr = ImageNet100ShardedDataset(str(root), split="train")
    ds_te = ImageNet100ShardedDataset(str(root), split="test")
    assert len(ds_tr) == 100, f"Expected 100 train imgs, got {len(ds_tr)}"
    assert len(ds_te) == 20, f"Expected 20 test imgs, got {len(ds_te)}"
    assert sorted(set(ds_tr.targets)) == list(range(10)), "Global labels 0..9 broken across shards!"
    assert sorted(set(ds_te.targets)) == list(range(10)), "Test labels 0..9 misaligned!"

    # Verify each path's parent folder synset maps to its exact global index
    for path_str, label in ds_tr.samples:
        syn = Path(path_str).parent.name
        assert ds_tr.synset_to_idx[syn] == label

    # Verify ImageNet-30-style deterministic subsetting (4 classes from 10)
    sub_synsets = select_imagenet30_synsets(str(root / "Labels.json"), num_classes=4)
    assert len(sub_synsets) == 4
    ds_sub = ImageNet100ShardedDataset(str(root), split="train", selected_synsets=sub_synsets)
    assert len(ds_sub) == 40
    assert sorted(set(ds_sub.targets)) == [0, 1, 2, 3]

    # Verify zero-leakage main + probe splits
    split_res = generate_and_save_splits(
        dataset_name="dummy",
        labels=ds_sub.targets,
        classes=sub_synsets,
        out_path=str(tmp_dir / "split.json"),
        val_ratio=0.20,
        probe_val_ratio=0.25,
        seed=42,
    )
    assert set(split_res["train_indices"]).isdisjoint(set(split_res["val_indices"]))
    assert set(split_res["probe_train_indices"]).isdisjoint(set(split_res["probe_val_indices"]))
    print("[1/8] PASS: Sharded ImageNet100 loader, global 0..9 mapping, subsetting & splits")


def test_2_patch_residual_hook() -> TinyTestViT:
    seed_everything(0)
    teacher = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=64, depth=12, num_heads=4)
    teacher.eval()
    x = torch.randn(4, 3, 64, 64)

    with PatchResidualHook(teacher, block_idx=8) as hook:
        logits_orig = teacher(x)
        assert hook.patch_tokens.shape == (4, 16, 64), f"Unexpected shape {hook.patch_tokens.shape}"
        assert hook.full_tokens.shape == (4, 17, 64)
        cls_orig = hook.full_tokens[:, :1, :].clone()

    with PatchResidualHook(teacher, block_idx=8, patch_modifier=lambda p: p * 0.0) as hook_mod:
        logits_mod = teacher(x)
        cls_mod = hook_mod.full_tokens[:, :1, :]
        assert torch.allclose(cls_orig, cls_mod, atol=1e-6), "[CLS] token must not be modified!"
    assert not torch.allclose(logits_orig, logits_mod), "Patch replacement did not change output!"
    print("[2/8] PASS: PatchResidualHook excludes [CLS] and replaces patches cleanly")
    return teacher


def test_3_topk_sae_and_auxk() -> TopKSAE:
    seed_everything(1)
    sae = TopKSAE(d_in=64, d_latent=128, k=8, k_aux=16, aux_alpha=1.0 / 32.0, dead_steps_threshold=2)
    # Create structured synthetic patch activations from 24 true latent directions
    true_dirs = torch.randn(24, 64)
    coeffs = torch.relu(torch.randn(512, 24)) * (torch.rand(512, 24) < 0.25)
    acts = coeffs @ true_dirs + 0.05 * torch.randn(512, 64)
    sae.initialize_b_pre(acts)

    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    losses = []
    for step in range(40):
        out = sae(acts)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        sae.project_decoder_grad()
        opt.step()
        sae.normalize_decoder()
        losses.append(float(out["recon_loss"].item()))

    assert losses[-1] < losses[0], f"SAE recon loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    col_norms = sae.W_dec.data.norm(dim=0)
    max_norm_err = float((col_norms - 1.0).abs().max().item())
    assert max_norm_err < 1e-5, f"Decoder column norm drift: {max_norm_err}"

    split_stats = sae.compute_feature_splitting_stats()
    assert -1.0 <= split_stats["max_cos_mean"] <= 1.0
    print(
        f"[3/8] PASS: TopKSAE + AuxK (recon {losses[0]:.4f}->{losses[-1]:.4f}, "
        f"max_norm_err={max_norm_err:.2e}, FVE={float(out['fve']):.3f})"
    )
    return sae


def test_4_sparse_vs_dense_importance(teacher: TinyTestViT, sae: TopKSAE):
    seed_everything(2)
    x = torch.randn(8, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    # Sparse gather path
    imp_res = compute_importance_scores(teacher, sae, loader, block_idx=8, num_classes=6, device="cpu")
    # Dense reference path
    dense_a = compute_importance_dense_batch(teacher, sae, x, block_idx=8)
    dense_i_global = dense_a.mean(dim=0)

    max_diff = float((imp_res["I_global"] - dense_i_global).abs().max().item())
    assert max_diff < 1e-5, f"Sparse vs dense importance mismatch: {max_diff}"
    print(f"[4/8] PASS: Sparse-gather I_i matches dense reference (max_diff={max_diff:.2e})")
    return imp_res, loader


def test_5_stratified_ablation(teacher: TinyTestViT, sae: TopKSAE, loader: DataLoader, imp_res: dict) -> None:
    alive_mask = imp_res["p_hat"] > 0.0
    abl = run_stratified_causal_ablation(
        teacher=teacher,
        sae=sae,
        dataloader=loader,
        i_scores=imp_res["I_global"],
        alive_mask=alive_mask,
        block_idx=8,
        n_top=8,
        n_mid=6,
        n_low=6,
        max_images=8,
        device="cpu",
    )
    assert np.isfinite(abl["spearman_rho"]), "Non-finite Spearman rho!"
    assert abl["num_features_tested"] > 0
    print(
        f"[5/8] PASS: Stratified causal ablation via cached blocks 10-12 "
        f"(tested={abl['num_features_tested']}, rho={abl['spearman_rho']:.3f})"
    )


def test_6_hurdle_loss_edge_cases() -> None:
    seed_everything(3)
    k = 6
    n = 32
    p_hat = torch.tensor([1e-4, 0.01, 0.05, 0.2, 0.5, 0.8])
    sigma = torch.tensor([0.5, 1.0, 2.0, 0.8, 1.2, 0.3])
    mean_pos_norm = torch.ones(k)
    criterion = SAEHurdleLoss(p_hat=p_hat, sigma=sigma, w_max=20.0, tau=4.0)

    # Craft explicit edge cases: col 0 has n_pos=0, col 1 has n_pos=1, col 2 has n_pos=N
    z_target = torch.zeros(n, k)
    z_target[0, 1] = 1.5          # n_pos == 1
    z_target[:, 2] = 2.0          # n_pos == N
    z_target[:5, 3] = 0.7         # normal
    z_target[:10, 4] = 1.1        # normal
    z_target[:2, 5] = 0.4         # n_pos == 2 (< tau)

    a_hat = torch.randn(n, k, requires_grad=True)
    m_hat = torch.randn(n, k, requires_grad=True)
    loss, details = criterion(a_hat, m_hat, z_target)
    loss.backward()

    assert torch.isfinite(loss), f"Non-finite SAEHurdleLoss: {loss}"
    assert torch.isfinite(a_hat.grad).all(), "NaN/Inf gradient in a_hat!"
    assert torch.isfinite(m_hat.grad).all(), "NaN/Inf gradient in m_hat!"
    assert float(m_hat.grad[:, 0].abs().max()) == 0.0, "Expected zero mag grad when n_pos==0!"

    # Verify HurdleLossAccumulator matches single-batch SAEHurdleLoss & null loss helper
    acc = HurdleLossAccumulator(criterion, device=torch.device("cpu"))
    acc.update(a_hat.detach()[:16], m_hat.detach()[:16], z_target[:16])
    acc.update(a_hat.detach()[16:], m_hat.detach()[16:], z_target[16:])
    acc_res = acc.compute()
    diff = float((acc_res["loss_per_feat"] - details["loss_per_feat"]).abs().max().item())
    assert diff < 1e-5, f"Accumulator mismatch: {diff}"

    null_l = compute_null_hurdle_loss_per_feat(z_target, p_hat, sigma, mean_pos_norm)
    assert torch.isfinite(null_l).all() and (null_l > 0).all()
    print(f"[6/8] PASS: SAEHurdleLoss edge cases (n_pos=0, 1, N; zero NaNs; acc_diff={diff:.2e})")


def test_7_gap_probe_and_rankings(teacher: TinyTestViT, sae: TopKSAE, loader: DataLoader, imp_res: dict):
    seed_everything(4)
    student = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
    alive_idx = torch.nonzero(imp_res["p_hat"] >= 1e-4, as_tuple=False).squeeze(-1)

    gap_res = compute_gap_scores(
        student=student,
        teacher=teacher,
        sae=sae,
        train_probe_loader=loader,
        val_probe_loader=loader,
        stats=imp_res,
        alive_indices=alive_idx,
        student_block_idx=8,
        teacher_block_idx=8,
        epochs=2,
        lr=1e-2,
        device="cpu",
    )
    g_full = gap_res["G_full"]
    assert float(g_full.min()) >= 0.0 and float(g_full.max()) <= 1.0, "G_i out of [0, 1]!"

    rankings = build_feature_rankings(
        i_global=imp_res["I_global"],
        i_cls=imp_res["I_cls"],
        g_scores=g_full,
        p_hat=imp_res["p_hat"],
        freq_threshold=1e-4,
        k_fracs=(0.10, 0.25, 1.0),
        num_freq_bins=5,
        seed=42,
    )
    assert rankings["freq_match_reports"]["k_10"]["bin_counts_exact_match"] is True
    assert "I_x_G_pct" in rankings["jaccard_overlap"]
    print(
        f"[7/8] PASS: Gap probe G_i in [0,1] (mean_skill={float(gap_res['skill_score_mean']):.3f}) "
        f"& exact bin-matched random selection"
    )
    return rankings


def test_8_student_training_resume_corruptions_stats(
    tmp_dir: Path,
    teacher: TinyTestViT,
    sae: TopKSAE,
    loader: DataLoader,
    rankings: dict,
    imp_res: dict,
) -> None:
    cfg = {
        "dataset_name": "dummy",
        "num_classes": 6,
        "teacher_arch": "tiny_test_vit_teacher",
        "student_arch": "tiny_test_vit_student",
        "block_idx": 8,
        "batch_size": 4,
        "epochs": 2,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "warmup_epochs": 1,
        "use_mixup_cutmix": False,
    }

    # Test key methods (including linear & MLP H2 control)
    for method, proj in [
        ("logit_kd", "linear"),
        ("feature_map_norm", "linear"),
        ("pca_huber", "linear"),
        ("sae_IxG", "linear"),
        ("sae_IxG", "mlp"),
    ]:
        out_dir = tmp_dir / f"run_{method}_{proj}"
        student = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
        res = train_student(
            cfg=cfg,
            method=method,
            out_dir=str(out_dir),
            seed=0,
            k_frac=0.25,
            projector_type=proj,
            mlp_hidden_dim=64,
            epochs=1,
            use_comet=False,
            loaders_override=(loader, loader, loader),
            teacher_override=teacher,
            student_override=student,
            sae_override=sae,
            selection_dict_override=rankings,
            stats_override=imp_res,
            device_override="cpu",
        )
        assert np.isfinite(res["last_train_loss"]), f"Non-finite loss for {method}/{proj}"

    # Checkpoint resume reproducibility check: 2 uninterrupted epochs vs 1 + resumed 1
    out_full = tmp_dir / "resume_full"
    out_split = tmp_dir / "resume_split"
    seed_everything(99)
    s_full = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
    init_state = {k: v.clone() for k, v in s_full.state_dict().items()}
    res_full = train_student(
        cfg=cfg,
        method="logit_kd",
        out_dir=str(out_full),
        seed=99,
        epochs=2,
        use_comet=False,
        loaders_override=(loader, loader, loader),
        teacher_override=teacher,
        student_override=s_full,
        device_override="cpu",
    )

    s_part1 = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
    s_part1.load_state_dict(init_state)
    train_student(
        cfg=cfg,
        method="logit_kd",
        out_dir=str(out_split),
        seed=99,
        epochs=1,
        use_comet=False,
        loaders_override=(loader, loader, loader),
        teacher_override=teacher,
        student_override=s_part1,
        device_override="cpu",
    )
    s_part2 = TinyTestViT(num_classes=6, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
    res_resumed = train_student(
        cfg={**cfg, "epochs": 2},
        method="logit_kd",
        out_dir=str(out_split),
        seed=99,
        epochs=2,
        resume_path=str(out_split / "last_ckpt.pt"),
        use_comet=False,
        loaders_override=(loader, loader, loader),
        teacher_override=teacher,
        student_override=s_part2,
        device_override="cpu",
    )
    resume_diff = abs(res_full["last_train_loss"] - res_resumed["last_train_loss"])
    assert resume_diff < 1e-5, f"Resume loss mismatch: {resume_diff}"

    # Verify all 15 ImageNet-C corruptions on 64x64x3 uint8
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for cname in CORRUPTION_NAMES:
        c_img = apply_corruption(img, cname, severity=3, seed=123)
        assert c_img.shape == (64, 64, 3) and c_img.dtype == np.uint8, f"Bad corruption output for {cname}"

    # Verify paired t-CI + 1000x test image bootstrap
    preds_a = [np.array([1, 1, 1, 0, 1, 1, 1, 0]) for _ in range(5)]
    preds_b = [np.array([1, 0, 1, 0, 1, 0, 1, 0]) for _ in range(5)]
    st = compare_methods_stats(
        scores_a=[72.5, 73.1, 72.8, 73.4, 72.9],
        scores_b=[71.2, 71.8, 71.5, 72.0, 71.7],
        preds_a_list=preds_a,
        preds_b_list=preds_b,
        n_bootstrap=1000,
    )
    assert st["h1_verdict"] == "strong_support"
    assert st["top1_paired_t_ci"]["ci_low"] > 0.0
    print(
        f"[8/8] PASS: Student trainer (5 methods + MLP H2), checkpoint resume (diff={resume_diff:.2e}), "
        f"15 ImageNet-C corruptions & paired t-CI stats"
    )


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="sae_kd_smoke_"))
    try:
        test_1_sharded_dataset_and_splits(tmp_dir)
        teacher = test_2_patch_residual_hook()
        sae = test_3_topk_sae_and_auxk()
        imp_res, loader = test_4_sparse_vs_dense_importance(teacher, sae)
        test_5_stratified_ablation(teacher, sae, loader, imp_res)
        test_6_hurdle_loss_edge_cases()
        rankings = test_7_gap_probe_and_rankings(teacher, sae, loader, imp_res)
        test_8_student_training_resume_corruptions_stats(tmp_dir, teacher, sae, loader, rankings, imp_res)
        print("\nALL 8/8 CPU SMOKE TESTS PASSED SUCCESSFULLY!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
