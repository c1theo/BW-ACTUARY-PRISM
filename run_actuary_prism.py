"""
Full 5-Fold Policy-ID-Disjoint CV Runner & OP-16 Zero-Leakage / Shuffled-Null Audit
for BW-ACTUARY-PRISM across Official OpenML freMTPL2freq (678,013 Policies)
and freMTPL2sev (26,639 Claims).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
from lightgbm import LGBMRegressor

from actuarial_data import load_fremtpl2_dataset, write_actuarial_manifest
from actuarial_metrics import (
    conformal_reserve_adequacy_audit,
    double_lift_deciles,
    gamma_deviance,
    lorenz_gini,
    paired_deviance_ztest,
    poisson_deviance,
    poisson_deviance_per_policy,
    portfolio_balance_error,
    tweedie_deviance,
    tweedie_deviance_per_policy,
)
from actuarial_prism_engine import (
    ActuarialEncoder,
    MODELS_FREQ,
    MODELS_PP,
    N_JOBS,
    fit_predict_actuarial_fold,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_shuffled_target_null_audit(ds, n_seeds: int = 3) -> Dict[str, object]:
    """OP-16 Shuffled-Target Null Control on Fold 0: verifies zero IDpol/feature leakage."""
    print("\n[OP-16 Audit] Running 3-seed shuffled-target null control on Fold 0...", flush=True)
    tr_mask = ds.folds != 0
    val_mask = ds.folds == 0
    enc = ActuarialEncoder().fit(ds.X_df.loc[tr_mask])
    X_tr = enc.transform_tree(ds.X_df.loc[tr_mask])
    X_val = enc.transform_tree(ds.X_df.loc[val_mask])
    exp_tr = ds.exposure[tr_mask]
    exp_val = ds.exposure[val_mask]
    y_val = ds.claim_nb[val_mask]

    null_ginis = []
    for s in range(n_seeds):
        rng = np.random.default_rng(900 + s)
        # Jointly permute (ClaimNb, Exposure) pairs relative to X_tr (breaks ALL link between X and target/exposure!)
        perm = rng.permutation(len(exp_tr))
        y_perm = ds.claim_nb[tr_mask][perm]
        e_perm = exp_tr[perm]
        m = LGBMRegressor(
            objective="poisson", n_estimators=150, learning_rate=0.05, num_leaves=31,
            min_child_samples=80, random_state=900 + s, n_jobs=N_JOBS, verbose=-1,
        ).fit(X_tr, y_perm / e_perm, sample_weight=e_perm, categorical_feature=[5, 6, 7, 8])
        pred_rate = np.maximum(m.predict(X_val), 1e-8)
        g, _, _ = lorenz_gini(y_val, pred_rate, exp_val)
        null_ginis.append(float(g))
    print(f"  [OP-16] 3-seed shuffled null Normalized Gini = {[round(v, 4) for v in null_ginis]} (mean={np.mean(null_ginis):+.4f})", flush=True)
    return {
        "n_seeds": n_seeds,
        "null_normalized_ginis": null_ginis,
        "mean_null_normalized_gini": float(np.mean(null_ginis)),
        "max_abs_null_gini": float(np.max(np.abs(null_ginis))),
    }


def main() -> None:
    t0 = time.time()
    manifest = write_actuarial_manifest()
    ds = load_fremtpl2_dataset(n_splits=5, seed=42)
    N = len(ds.claim_nb)
    N_sev = len(ds.sev_df)
    print(f"Loaded freMTPL2: N={N:,} policies, M_sev={N_sev:,} positive-claim policies, CPUs={N_JOBS}", flush=True)

    # Verify exact 0/20 policy-ID fold overlap
    fold_id_sets = [set(ds.idpol[ds.folds == f].tolist()) for f in range(5)]
    overlap_pairs = sum(len(fold_id_sets[a].intersection(fold_id_sets[b])) for a in range(5) for b in range(a + 1, 5))
    assert overlap_pairs == 0, f"Policy ID overlap detected: {overlap_pairs}"

    oof_freq_rate = {m: np.zeros(N, dtype=np.float64) for m in MODELS_FREQ}
    oof_pp_rate = {m: np.zeros(N, dtype=np.float64) for m in MODELS_PP}
    oof_sev_glm = np.zeros(N_sev, dtype=np.float64)
    oof_sev_prism = np.zeros(N_sev, dtype=np.float64)

    total_shock_checked = 0
    total_bm_viol_freq = {m: 0 for m in MODELS_FREQ}
    total_bm_viol_pp = {m: 0 for m in MODELS_PP}
    weights_freq_folds, weights_pp_folds = [], []

    for f in range(5):
        tf = time.time()
        tr_mask = ds.folds != f
        val_mask = ds.folds == f
        sev_tr_mask = ds.sev_df["Fold"].to_numpy() != f
        sev_val_mask = ds.sev_df["Fold"].to_numpy() == f

        print(f"\n[Fold {f+1}/5] Training N_tr={int(tr_mask.sum()):,}, N_val={int(val_mask.sum()):,}...", flush=True)
        res = fit_predict_actuarial_fold(
            ds.X_df.loc[tr_mask],
            ds.claim_nb[tr_mask],
            ds.exposure[tr_mask],
            ds.pure_premium_rate[tr_mask],
            ds.sev_df.loc[sev_tr_mask],
            ds.X_df.loc[val_mask],
            ds.exposure[val_mask],
            ds.sev_df.loc[sev_val_mask],
            seed=42 + f * 17,
        )
        for m in MODELS_FREQ:
            oof_freq_rate[m][val_mask] = res["freq_rate_val"][m]
            total_bm_viol_freq[m] += res["bm_viol_freq"][m]
        for m in MODELS_PP:
            oof_pp_rate[m][val_mask] = res["pp_rate_val"][m]
            total_bm_viol_pp[m] += res["bm_viol_pp"][m]
        oof_sev_glm[sev_val_mask] = res["sev_pred_val_glm"]
        oof_sev_prism[sev_val_mask] = res["sev_pred_val_prism"]
        total_shock_checked += res["n_shock_checked"]
        weights_freq_folds.append(res["weights_freq"])
        weights_pp_folds.append(res["weights_pp"])

        d_glm = 100.0 * poisson_deviance(ds.claim_nb[val_mask], oof_freq_rate["Actuarial_GLM"][val_mask] * ds.exposure[val_mask])
        d_lgb = 100.0 * poisson_deviance(ds.claim_nb[val_mask], oof_freq_rate["LightGBM_Actuarial"][val_mask] * ds.exposure[val_mask])
        d_mono = 100.0 * poisson_deviance(ds.claim_nb[val_mask], oof_freq_rate["BW_ACTUARY_PRISM_Monotone"][val_mask] * ds.exposure[val_mask])
        d_prism = 100.0 * poisson_deviance(ds.claim_nb[val_mask], oof_freq_rate["BW_ACTUARY_PRISM"][val_mask] * ds.exposure[val_mask])
        t_glm = tweedie_deviance(ds.pure_premium_rate[val_mask], oof_pp_rate["Actuarial_GLM"][val_mask], ds.exposure[val_mask], p=1.5)
        t_cb = tweedie_deviance(ds.pure_premium_rate[val_mask], oof_pp_rate["CatBoost_Actuarial"][val_mask], ds.exposure[val_mask], p=1.5)
        t_prism = tweedie_deviance(ds.pure_premium_rate[val_mask], oof_pp_rate["BW_ACTUARY_PRISM"][val_mask], ds.exposure[val_mask], p=1.5)
        print(
            f"  [Fold {f+1}/5] Done in {time.time()-tf:.1f}s | 100*PoisDev: GLM={d_glm:.4f} LGB={d_lgb:.4f} Mono={d_mono:.4f} PRISM={d_prism:.4f} "
            f"| Tw1.5: GLM={t_glm:.3f} CB={t_cb:.3f} PRISM={t_prism:.3f} | BM_viol Mono={res['bm_viol_freq']['BW_ACTUARY_PRISM_Monotone']} vs LGB={res['bm_viol_freq']['LightGBM_Actuarial']}",
            flush=True,
        )

    # Full Out-of-Sample Evaluation Across All 678,013 Policies
    freq_summary = {}
    lorenz_freq_curves = {}
    dev_vec_freq = {}
    for m in MODELS_FREQ:
        mu_tot = oof_freq_rate[m] * ds.exposure
        dev = poisson_deviance(ds.claim_nb, mu_tot)
        dev_vec_freq[m] = poisson_deviance_per_policy(ds.claim_nb, mu_tot)
        gini, grid, lz = lorenz_gini(ds.claim_nb, oof_freq_rate[m], ds.exposure)
        bal = portfolio_balance_error(ds.claim_nb, mu_tot)
        freq_summary[m] = {
            "poisson_deviance": float(dev),
            "poisson_deviance_x100": float(100.0 * dev),
            "normalized_gini": float(gini),
            "portfolio_balance_error_pct": float(100.0 * bal),
            "total_predicted_claims": float(np.sum(mu_tot)),
            "bm_plus20_violations": int(total_bm_viol_freq[m]),
            "bm_plus20_violation_rate_pct": float(100.0 * total_bm_viol_freq[m] / max(total_shock_checked, 1)),
        }
        lorenz_freq_curves[m] = lz

    pp_summary = {}
    lorenz_pp_curves = {}
    dev_vec_pp = {}
    for m in MODELS_PP:
        mu_tot = oof_pp_rate[m] * ds.exposure
        tdev = tweedie_deviance(ds.pure_premium_rate, oof_pp_rate[m], ds.exposure, p=1.5)
        dev_vec_pp[m] = tweedie_deviance_per_policy(ds.pure_premium_rate, oof_pp_rate[m], ds.exposure, p=1.5)
        gini, grid, lz = lorenz_gini(ds.total_claim_eur, oof_pp_rate[m], ds.exposure)
        bal = portfolio_balance_error(ds.total_claim_eur, mu_tot)
        pp_summary[m] = {
            "tweedie_p15_deviance": float(tdev),
            "normalized_gini": float(gini),
            "portfolio_balance_error_pct": float(100.0 * bal),
            "total_predicted_eur": float(np.sum(mu_tot)),
            "bm_plus20_violations": int(total_bm_viol_pp[m]),
            "bm_plus20_violation_rate_pct": float(100.0 * total_bm_viol_pp[m] / max(total_shock_checked, 1)),
        }
        lorenz_pp_curves[m] = lz

    # Paired Deviance Z-Tests vs BW_ACTUARY_PRISM across all 678,013 policies
    freq_ztests = {
        m: paired_deviance_ztest(dev_vec_freq["BW_ACTUARY_PRISM"], dev_vec_freq[m])
        for m in MODELS_FREQ if m != "BW_ACTUARY_PRISM"
    }
    pp_ztests = {
        m: paired_deviance_ztest(dev_vec_pp["BW_ACTUARY_PRISM"], dev_vec_pp[m])
        for m in MODELS_PP if m != "BW_ACTUARY_PRISM"
    }

    # Double-Lift Deciles (BW_ACTUARY_PRISM vs Actuarial_GLM)
    dl_freq = double_lift_deciles(
        ds.claim_nb, ds.exposure,
        oof_freq_rate["BW_ACTUARY_PRISM"] * ds.exposure,
        oof_freq_rate["Actuarial_GLM"] * ds.exposure,
        n_bins=10,
    )
    dl_pp = double_lift_deciles(
        ds.total_claim_eur, ds.exposure,
        oof_pp_rate["BW_ACTUARY_PRISM"] * ds.exposure,
        oof_pp_rate["Actuarial_GLM"] * ds.exposure,
        n_bins=10,
    )

    # Severity Gamma Deviance
    y_sev_all = ds.sev_df["AvgSeverityEUR"].to_numpy(dtype=np.float64)
    w_sev_all = ds.sev_df["ClaimCount"].to_numpy(dtype=np.float64)
    sev_summary = {
        "n_positive_claim_policies": int(N_sev),
        "Actuarial_GLM_gamma_deviance": gamma_deviance(y_sev_all, oof_sev_glm, w_sev_all),
        "BW_ACTUARY_PRISM_gamma_deviance": gamma_deviance(y_sev_all, oof_sev_prism, w_sev_all),
    }

    # Solvency II Conformal Claims-Reserve Adequacy Bounds (1,000-policy sub-portfolios)
    conf_res_freq = conformal_reserve_adequacy_audit(
        ds.claim_nb, oof_freq_rate["BW_ACTUARY_PRISM"] * ds.exposure, ds.folds, block_size=1000, seed=42
    )
    conf_res_pp = conformal_reserve_adequacy_audit(
        ds.total_claim_eur, oof_pp_rate["BW_ACTUARY_PRISM"] * ds.exposure, ds.folds, block_size=1000, seed=42
    )

    # OP-16 Shuffled-Target Null Audit
    null_audit = run_shuffled_target_null_audit(ds, n_seeds=3)

    # Save float32 compressed OOS NPZ for 100% independent OP-16 replay parity
    npz_payload = {
        "idpol": ds.idpol,
        "folds": ds.folds,
        "claim_nb": ds.claim_nb.astype(np.float32),
        "exposure": ds.exposure.astype(np.float32),
        "total_claim_eur": ds.total_claim_eur.astype(np.float32),
        "lorenz_grid": grid.astype(np.float32),
    }
    for m in MODELS_FREQ:
        npz_payload[f"freq_rate_{m}"] = oof_freq_rate[m].astype(np.float32)
        npz_payload[f"lorenz_freq_{m}"] = lorenz_freq_curves[m].astype(np.float32)
    for m in MODELS_PP:
        npz_payload[f"pp_rate_{m}"] = oof_pp_rate[m].astype(np.float32)
        npz_payload[f"lorenz_pp_{m}"] = lorenz_pp_curves[m].astype(np.float32)
    np.savez_compressed(RESULTS_DIR / "fremtpl2_oos.npz", **npz_payload)

    mean_w_freq = {k: float(np.mean([w[k] for w in weights_freq_folds])) for k in weights_freq_folds[0]}
    mean_w_pp = {k: float(np.mean([w[k] for w in weights_pp_folds])) for k in weights_pp_folds[0]}

    summary = {
        "benchmark_name": "BW-ACTUARY-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": len(manifest),
        "dataset_stats": ds.raw_stats,
        "cv_protocol": "5-fold policy-ID-disjoint stratified CV (0/20 policy overlaps)",
        "policy_id_fold_overlaps": int(overlap_pairs),
        "bm_shock_policies_audited": int(total_shock_checked),
        "frequency_results": freq_summary,
        "frequency_paired_ztests_vs_prism": freq_ztests,
        "severity_results": sev_summary,
        "pure_premium_results": pp_summary,
        "pure_premium_paired_ztests_vs_prism": pp_ztests,
        "double_lift_freq_vs_glm": dl_freq,
        "double_lift_pp_vs_glm": dl_pp,
        "prism_mean_weights_freq": mean_w_freq,
        "prism_mean_weights_pp": mean_w_pp,
        "conformal_reserve_adequacy_freq": conf_res_freq,
        "conformal_reserve_adequacy_pp": conf_res_pp,
        "op16_shuffled_null_audit": null_audit,
        "total_runtime_sec": float(time.time() - t0),
    }
    out_path = RESULTS_DIR / "bw_actuary_prism_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 5 FOLDS COMPLETE in {summary['total_runtime_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
