"""
Generate Publication-Quality 300-DPI 4-Panel Actuarial Pricing & Solvency II Dashboard
for BW-ACTUARY-PRISM on Official freMTPL2freq (678,013) + freMTPL2sev (26,639)
(Deen Aslam, Theo Coleman | BespokeWorks AI Ltd).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "bw_actuary_prism_summary.json"
OUT_PNG = RESULTS_DIR / "bw_actuary_prism_dashboard.png"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "fremtpl2_oos.npz")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    c_prism = "#0B5394"
    c_glm = "#6E7B8B"
    c_lgb = "#009E73"
    c_xgb = "#E69F00"
    c_cb = "#CC79A7"
    c_cann = "#D55E00"

    models_order = [
        ("Actuarial GLM", "Actuarial_GLM", c_glm),
        ("CANN (Wuthrich)", "CANN_Actuarial", c_cann),
        ("CatBoost", "CatBoost_Actuarial", c_cb),
        ("XGBoost", "XGBoost_Actuarial", c_xgb),
        ("LightGBM", "LightGBM_Actuarial", c_lgb),
        ("PRISM-Monotone", "BW_ACTUARY_PRISM_Monotone", "#2E8B57"),
        ("BW-ACTUARY-PRISM", "BW_ACTUARY_PRISM", c_prism),
    ]

    # ------------------------------------------------------------------
    # Panel A: Out-of-Sample Poisson Deviance (100x, Lower = Better)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    f_res = data["frequency_results"]
    pp_res = data["pure_premium_results"]
    y_pos = np.arange(len(models_order))
    p_devs = [f_res[mk]["poisson_deviance_x100"] for _, mk, _ in models_order]
    cols = [c for _, _, c in models_order]
    bars = ax.barh(y_pos, p_devs, height=0.58, color=cols, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _, _ in models_order])
    ax.invert_yaxis()
    min_d, max_d = min(p_devs), max(p_devs)
    pad = max((max_d - min_d) * 0.45, 0.25)
    ax.set_xlim(max(0.0, min_d - pad * 0.7), max_d + pad * 1.1)
    for b, (lbl, mk, col) in zip(bars, models_order):
        v = f_res[mk]["poisson_deviance_x100"]
        g = f_res[mk]["normalized_gini"]
        ax.text(
            v + (max_d - min_d) * 0.03,
            b.get_y() + b.get_height() / 2.0,
            f"{v:.4f}  (Gini {g:.4f})",
            va="center", ha="left", fontsize=8.0,
            fontweight="bold" if mk == "BW_ACTUARY_PRISM" else "normal",
            color=col,
        )
    ax.set_xlabel("Out-of-Sample Mean Poisson Deviance x 100 (Lower = Better)")
    ax.set_title("A. 5-Fold OOS Claim Frequency Accuracy (N = 678,013 Policies)")

    # ------------------------------------------------------------------
    # Panel B: Actuarial Double-Lift Decile Chart (BW-ACTUARY-PRISM vs GLM)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    dl = data["double_lift_freq_vs_glm"]
    decs = np.array(dl["decile"])
    obs = np.array(dl["observed_rate"]) * 100.0
    mod = np.array(dl["model_rate"]) * 100.0
    glm = np.array(dl["glm_rate"]) * 100.0

    ax.plot(decs, obs, "ko-", linewidth=2.2, markersize=6.0, label="Observed Claim Frequency (%)")
    ax.plot(decs, mod, "s--", color=c_prism, linewidth=2.0, markersize=5.5, label="BW-ACTUARY-PRISM Predicted (%)")
    ax.plot(decs, glm, "^:", color="#C0392B", linewidth=1.8, markersize=5.5, label="Canonical Wuthrich GLM (%)")
    ax.set_xticks(decs)
    ax.set_xlabel("Equal-Exposure Decile (Sorted by PRISM / GLM Risk Ratio)")
    ax.set_ylabel("Annualized Claim Frequency (%)")
    ax.set_title("B. Actuarial Double-Lift Chart: BW-ACTUARY-PRISM vs Wuthrich GLM")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3, loc="upper left")

    # ------------------------------------------------------------------
    # Panel C: Exposure-Weighted Lorenz Curves (Pure Premium, N = 678,013)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    grid = npz["lorenz_grid"] * 100.0
    ax.plot(grid, grid, color="#999999", linestyle=":", linewidth=1.1, label="Random Tariff (Gini = 0.000)")
    for lbl, mk, col, ls, lw_w in [
        ("BW-ACTUARY-PRISM", "BW_ACTUARY_PRISM", c_prism, "-", 2.2),
        ("LightGBM Tweedie", "LightGBM_Actuarial", c_lgb, "--", 1.5),
        ("CatBoost Tweedie", "CatBoost_Actuarial", c_cb, "-.", 1.4),
        ("Canonical GLM", "Actuarial_GLM", c_glm, ":", 1.6),
    ]:
        lz = npz[f"lorenz_pp_{mk}"] * 100.0
        g_pp = pp_res[mk]["normalized_gini"]
        td_pp = pp_res[mk]["tweedie_p15_deviance"]
        ax.plot(grid, lz, color=col, linestyle=ls, linewidth=lw_w,
                label=f"{lbl} (Gini {g_pp:.3f} | Tw {td_pp:.2f})")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Cumulative Portfolio Exposure Ordered by Predicted Risk (%)")
    ax.set_ylabel("Cumulative Observed Claim Losses (%)")
    ax.set_title("C. Pure Premium Lorenz Curves & Tweedie (p=1.5) Discrimination")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.9, loc="upper left")

    # ------------------------------------------------------------------
    # Panel D: Bonus-Malus (+20 CRM Shock) Monotonicity Violations & Solvency II Audit
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bm_models = [
        ("CatBoost", "CatBoost_Actuarial", c_cb),
        ("LightGBM", "LightGBM_Actuarial", c_lgb),
        ("XGBoost", "XGBoost_Actuarial", c_xgb),
        ("CANN", "CANN_Actuarial", c_cann),
        ("Actuarial GLM", "Actuarial_GLM", c_glm),
        ("PRISM-Monotone", "BW_ACTUARY_PRISM_Monotone", c_prism),
    ]
    yp = np.arange(len(bm_models))
    v_pcts = [f_res[mk]["bm_plus20_violation_rate_pct"] for _, mk, _ in bm_models]
    v_cnts = [f_res[mk]["bm_plus20_violations"] for _, mk, _ in bm_models]
    b_cols = [c for _, _, c in bm_models]
    bars_d = ax.barh(yp, v_pcts, height=0.52, color=b_cols, edgecolor="white")
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for lbl, _, _ in bm_models])
    ax.invert_yaxis()
    xmax = max(max(v_pcts) * 1.48, 5.0)
    ax.set_xlim(0, xmax)
    ax.set_ylim(6.95, -0.55)
    for b, pct, cnt, (_, mk, col) in zip(bars_d, v_pcts, v_cnts, bm_models):
        txt = f"0 / {data['bm_shock_policies_audited']:,} (0.000% PASS)" if cnt == 0 else f"{cnt:,} ({pct:.2f}%)"
        ax.text(
            pct + xmax * 0.015,
            b.get_y() + b.get_height() / 2.0,
            txt,
            va="center", ha="left", fontsize=8.0,
            fontweight="bold" if mk == "BW_ACTUARY_PRISM_Monotone" else "normal",
            color="#0B5394" if cnt == 0 and mk == "BW_ACTUARY_PRISM_Monotone" else col,
        )
    ax.set_xlabel("Illegal Bonus-Malus (+20 CRM Shock) Rate Inversions (%)")
    ax.set_title("D. Regulatory Bonus-Malus Monotonicity & Solvency II Reserve Audit")

    cf = data["conformal_reserve_adequacy_freq"]
    cp = data["conformal_reserve_adequacy_pp"]
    bal_f = f_res["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"]
    bal_p = pp_res["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"]
    null_g = data["op16_shuffled_null_audit"]["mean_null_normalized_gini"]
    box_txt = (
        f"Portfolio Balance Error (OOS): Freq = {bal_f:.3f}%  |  Pure Premium = {bal_p:.3f}%  |  Shuffled-Null Gini = {null_g:+.4f}\n"
        f"Solvency II Conformal Reserve Adequacy (1,000-Policy Sub-Portfolios): "
        f"90%={cp['reserve_adequacy_90pct']*100:.1f}%, 95%={cp['reserve_adequacy_95pct']*100:.1f}%, 99%={cp['reserve_adequacy_99pct']*100:.1f}%"
    )
    ax.text(
        0.50, 0.025, box_txt,
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F7FA", edgecolor="#B0C4DE"),
    )

    fig.suptitle(
        "BW-ACTUARY-PRISM: European Motor Actuarial Pricing Benchmark on freMTPL2 (678,013 Policies | Deen Aslam, Theo Coleman)",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.065, wspace=0.26, hspace=0.30)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
