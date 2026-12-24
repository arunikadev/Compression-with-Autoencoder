import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


def paired_t_ci(deltas: Sequence[float], alpha: float = 0.05) -> Dict[str, float]:
    """Compute paired t-distribution confidence interval across seeds (df = n - 1)."""
    d = np.asarray(deltas, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    if n < 2:
        return {
            "n_seeds": n,
            "mean_delta": mean_d,
            "std_delta": 0.0,
            "ci_low": mean_d,
            "ci_high": mean_d,
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "positive_seeds": int(np.sum(d > 0)),
        }
    std_d = float(np.std(d, ddof=1))
    se = std_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    ci_low = mean_d - t_crit * se
    ci_high = mean_d + t_crit * se
    if se > 1e-12:
        t_stat = mean_d / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat = float("inf") if mean_d > 0 else (float("-inf") if mean_d < 0 else 0.0)
        p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0

    return {
        "n_seeds": n,
        "mean_delta": mean_d,
        "std_delta": std_d,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "positive_seeds": int(np.sum(d > 0)),
    }


def paired_image_bootstrap(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """1,000x paired bootstrap over test images for a single seed's prediction pair."""
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = (a - b) * 100.0
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    return {
        "obs_delta": float(diff.mean()),
        "boot_ci_low": float(np.quantile(boot_means, 0.025)),
        "boot_ci_high": float(np.quantile(boot_means, 0.975)),
        "boot_p_gt_zero": float(np.mean(boot_means > 0.0)),
    }


def compare_methods_stats(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    preds_a_list: Optional[Sequence[np.ndarray]] = None,
    preds_b_list: Optional[Sequence[np.ndarray]] = None,
    robust_a: Optional[Sequence[float]] = None,
    robust_b: Optional[Sequence[float]] = None,
    worstk_a: Optional[Sequence[float]] = None,
    worstk_b: Optional[Sequence[float]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compare method A vs control B across matched seeds and evaluate H1 criteria (v2 Section 8)."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    assert len(sa) == len(sb) and len(sa) > 0
    deltas = (sa - sb).tolist()
    top1_ci = paired_t_ci(deltas)

    result: Dict[str, object] = {
        "method_a_mean": float(sa.mean()),
        "method_a_std": float(sa.std(ddof=1)) if len(sa) > 1 else 0.0,
        "method_b_mean": float(sb.mean()),
        "method_b_std": float(sb.std(ddof=1)) if len(sb) > 1 else 0.0,
        "paired_deltas": deltas,
        "top1_paired_t_ci": top1_ci,
    }

    if preds_a_list is not None and preds_b_list is not None:
        per_seed_boot = []
        for s_idx, (ca, cb) in enumerate(zip(preds_a_list, preds_b_list)):
            per_seed_boot.append(
                paired_image_bootstrap(ca, cb, n_resamples=n_bootstrap, seed=seed + s_idx)
            )
        result["per_seed_image_bootstrap"] = per_seed_boot

    robust_ci = None
    if robust_a is not None and robust_b is not None:
        robust_ci = paired_t_ci((np.asarray(robust_a) - np.asarray(robust_b)).tolist())
        result["imagenetc_paired_t_ci"] = robust_ci

    worstk_ci = None
    if worstk_a is not None and worstk_b is not None:
        worstk_ci = paired_t_ci((np.asarray(worstk_a) - np.asarray(worstk_b)).tolist())
        result["worstk_paired_t_ci"] = worstk_ci

    # Evaluate H1 criteria per v2 Section 8
    n = len(sa)
    min_pos_seeds = max(1, int(np.ceil(0.8 * n)))  # 4/5 for 5 seeds, 3/3 for 3 seeds
    strong = bool(top1_ci["ci_low"] > 0.0 and top1_ci["positive_seeds"] >= min_pos_seeds)
    partial_robust = bool(
        robust_ci is not None and robust_ci["ci_low"] > 0.0 and robust_ci["positive_seeds"] >= min_pos_seeds
    )
    partial_worstk = bool(
        worstk_ci is not None and worstk_ci["ci_low"] > 0.0 and worstk_ci["positive_seeds"] >= min_pos_seeds
    )

    if strong:
        verdict = "strong_support"
    elif partial_robust or partial_worstk:
        verdict = "partial_support"
    else:
        verdict = "not_supported"

    result["h1_verdict"] = verdict
    return result


def _load_eval_dirs(dirs: Sequence[str]):
    top1s, worstks, robusts, corrects = [], [], [], []
    has_robust = True
    for d in dirs:
        p = Path(d)
        with open(p / "eval_report.json", "r", encoding="utf-8") as f:
            rep = json.load(f)
        top1s.append(float(rep["clean_test"]["top1"]))
        worstks.append(float(rep["clean_test"]["worst_k_acc"]))
        if "imagenetc" in rep:
            robusts.append(float(rep["imagenetc"]["imagenetc_mean_acc"]))
        else:
            has_robust = False
        npz_path = p / "preds.npz"
        if npz_path.exists():
            corrects.append(np.load(str(npz_path))["correct"])
    return (
        top1s,
        worstks,
        robusts if has_robust and len(robusts) == len(dirs) else None,
        corrects if len(corrects) == len(dirs) else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired statistical comparison across matched seeds.")
    parser.add_argument("--method-a-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--method-b-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    ta, wa, ra, ca = _load_eval_dirs(args.method_a_dirs)
    tb, wb, rb, cb = _load_eval_dirs(args.method_b_dirs)

    res = compare_methods_stats(
        scores_a=ta,
        scores_b=tb,
        preds_a_list=ca,
        preds_b_list=cb,
        robust_a=ra,
        robust_b=rb,
        worstk_a=wa,
        worstk_b=wb,
        n_bootstrap=args.n_bootstrap,
    )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({"h1_verdict": res["h1_verdict"], "top1_paired_t_ci": res["top1_paired_t_ci"]}, indent=2))


if __name__ == "__main__":
    main()
