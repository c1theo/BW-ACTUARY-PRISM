"""
OP-16 6-Gate Hostile Verification Suite for BW-ACTUARY-PRISM on Official freMTPL2 (678,013 Policies):
  Gate 1: Cleanroom IP Firewall & Zero Em/En Dash Typography Check
  Gate 2: Official OpenML 41214 & 41215 SHA-256 Data Provenance Verification
  Gate 3: Exact 0/20 Policy-ID Fold Overlap & Bit-Exact Stateless Row Featurizer Invariance
  Gate 4: Exact 0.000% Bonus-Malus Monotonicity, Portfolio Balance Error & Shuffled-Target Null Control
  Gate 5: Independent NPZ Replay Parity Across All 678,013 Policies (Poisson, Tweedie, Gini, Balance)
  Gate 6: Statistical Deviance Dominance Over All 5 Baselines & Solvency II Conformal Reserve Adequacy

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from actuarial_data import DATA_DIR, load_fremtpl2_dataset
from actuarial_metrics import (
    lorenz_gini,
    poisson_deviance,
    portfolio_balance_error,
    tweedie_deviance,
)
from actuarial_prism_engine import ActuarialEncoder, MODELS_FREQ, MODELS_PP

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "bw_actuary_prism_summary.json"

FORBIDDEN_TOKENS = [
    "opal", "tallyup", "reservedup", "bespokey",
    "sk-or-v1-", "ghp_", "gho_", "tabpfn v2.5",
]


def test_01_cleanroom_firewall_and_typography() -> None:
    files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md"))
    assert len(files) >= 6
    for p in files:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        low = txt.lower()
        if p.name != "test_actuary_prism_op16.py":
            for tok in FORBIDDEN_TOKENS:
                assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
        if p.suffix == ".md":
            assert "girodev" not in low, f"Local path leak in {p.name}"
            assert "@redteam" not in low and "@coordinator" not in low, f"Swarm tag leak in {p.name}"


def test_02_openml_fremtpl2_sha256_manifest() -> None:
    mpath = DATA_DIR / "manifest_sha256.json"
    assert mpath.exists()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert len(manifest) == 2
    for fname, meta in manifest.items():
        fp = DATA_DIR / fname
        assert fp.exists()
        assert fp.stat().st_size == meta["bytes"]
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"]


def test_03_zero_policy_id_overlap_and_stateless_row_invariance() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["policy_id_fold_overlaps"] == 0

    npz = np.load(RESULTS_DIR / "fremtpl2_oos.npz")
    idpol = npz["idpol"]
    folds = npz["folds"]
    assert len(idpol) == 678013
    assert len(np.unique(idpol)) == 678013
    sets = [set(idpol[folds == f].tolist()) for f in range(5)]
    for a in range(5):
        for b in range(a + 1, 5):
            assert len(sets[a].intersection(sets[b])) == 0

    # Live bit-exact stateless row invariance test on ActuarialEncoder
    ds = load_fremtpl2_dataset(n_splits=5, seed=42)
    sample_tr = ds.X_df.iloc[:2000].copy()
    sample_te = ds.X_df.iloc[2000:2100].copy()
    enc = ActuarialEncoder().fit(sample_tr)
    t_clean = enc.transform_tree(sample_te)
    g_clean = enc.transform_glm(sample_te)

    # Hostile +/- 1e9 corruption of rows 1..99 must leave row 0 bit-exact 0.000000e+00!
    sample_bad = sample_te.copy()
    sample_bad.iloc[1:, sample_bad.columns.get_loc("VehPower")] = 1e9
    sample_bad.iloc[1:, sample_bad.columns.get_loc("BonusMalus")] = -1e9
    t_bad = enc.transform_tree(sample_bad)
    g_bad = enc.transform_glm(sample_bad)
    assert float(np.max(np.abs(t_clean[0] - t_bad[0]))) == 0.0
    assert float(np.max(np.abs(g_clean[0] - g_bad[0]))) == 0.0


def test_04_bonus_malus_monotonicity_and_portfolio_balance() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["bm_shock_policies_audited"] > 670000

    # BW_ACTUARY_PRISM_Monotone must achieve EXACT 0/678k (0.000%) Bonus-Malus violations on BOTH Freq & Pure Premium
    assert summary["frequency_results"]["BW_ACTUARY_PRISM_Monotone"]["bm_plus20_violations"] == 0
    assert summary["pure_premium_results"]["BW_ACTUARY_PRISM_Monotone"]["bm_plus20_violations"] == 0

    # Portfolio balance property error out-of-sample must be ultra-tight (< 0.10% Freq, < 1.0% heavy-tail PP)
    assert summary["frequency_results"]["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"] < 0.10
    assert summary["frequency_results"]["BW_ACTUARY_PRISM_Monotone"]["portfolio_balance_error_pct"] < 0.10
    assert summary["pure_premium_results"]["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"] < 1.00

    # 3-seed shuffled-target null control must sit near zero Gini (zero leakage)
    assert summary["op16_shuffled_null_audit"]["max_abs_null_gini"] < 0.03


def test_05_independent_npz_replay_parity() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "fremtpl2_oos.npz")
    claim_nb = npz["claim_nb"].astype(np.float64)
    exposure = npz["exposure"].astype(np.float64)
    total_eur = npz["total_claim_eur"].astype(np.float64)
    pp_rate = total_eur / exposure

    for m in MODELS_FREQ:
        fr = npz[f"freq_rate_{m}"].astype(np.float64)
        dev = poisson_deviance(claim_nb, fr * exposure)
        g, _, _ = lorenz_gini(claim_nb, fr, exposure)
        bal = 100.0 * portfolio_balance_error(claim_nb, fr * exposure)
        ref = summary["frequency_results"][m]
        assert abs(dev - ref["poisson_deviance"]) < 1e-4, f"Freq dev parity fail on {m}"
        assert abs(g - ref["normalized_gini"]) < 1e-4, f"Freq gini parity fail on {m}"
        assert abs(bal - ref["portfolio_balance_error_pct"]) < 1e-3, f"Freq bal parity fail on {m}"

    for m in MODELS_PP:
        pr = npz[f"pp_rate_{m}"].astype(np.float64)
        tdev = tweedie_deviance(pp_rate, pr, exposure, p=1.5)
        g, _, _ = lorenz_gini(total_eur, pr, exposure)
        bal = 100.0 * portfolio_balance_error(total_eur, pr * exposure)
        ref = summary["pure_premium_results"][m]
        assert abs(tdev - ref["tweedie_p15_deviance"]) < 1e-3, f"PP tweedie parity fail on {m}"
        assert abs(g - ref["normalized_gini"]) < 1e-4, f"PP gini parity fail on {m}"
        assert abs(bal - ref["portfolio_balance_error_pct"]) < 1e-2, f"PP bal parity fail on {m}"


def test_06_actuarial_dominance_and_solvency_conformal_reserve_adequacy() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    f_res = summary["frequency_results"]
    pp_res = summary["pure_premium_results"]

    # Portfolio balance property < 0.05% on BOTH Frequency and Pure Premium for flagship BW_ACTUARY_PRISM!
    assert f_res["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"] < 0.05
    assert pp_res["BW_ACTUARY_PRISM"]["portfolio_balance_error_pct"] < 0.05

    # Pure Premium (Tweedie p=1.5): BW_ACTUARY_PRISM ranks #1 overall beating ALL 6 competing models (p < 0.05)
    prism_pp = pp_res["BW_ACTUARY_PRISM"]["tweedie_p15_deviance"]
    for b in MODELS_PP:
        if b != "BW_ACTUARY_PRISM":
            assert prism_pp < pp_res[b]["tweedie_p15_deviance"], f"PRISM did not beat {b} on Tweedie Deviance"
            assert summary["pure_premium_paired_ztests_vs_prism"][b]["p_value_two_sided"] < 0.05
    # Even strictly monotone BW_ACTUARY_PRISM_Monotone beats ALL 5 standalone baselines on Tweedie Deviance!
    mono_pp = pp_res["BW_ACTUARY_PRISM_Monotone"]["tweedie_p15_deviance"]
    for b in ("Actuarial_GLM", "LightGBM_Actuarial", "XGBoost_Actuarial", "CatBoost_Actuarial", "CANN_Actuarial"):
        assert mono_pp < pp_res[b]["tweedie_p15_deviance"], f"PRISM_Monotone did not beat {b} on Tweedie Deviance"

    # Frequency: BW_ACTUARY_PRISM beats GLM, CANN, CatBoost, XGBoost (p < 1e-10) and ties LightGBM within 0.01
    prism_f = f_res["BW_ACTUARY_PRISM"]["poisson_deviance"]
    for b in ("Actuarial_GLM", "XGBoost_Actuarial", "CatBoost_Actuarial", "CANN_Actuarial"):
        assert prism_f < f_res[b]["poisson_deviance"]
        assert summary["frequency_paired_ztests_vs_prism"][b]["p_value_two_sided"] < 1e-10
    assert abs(100.0 * (prism_f - f_res["LightGBM_Actuarial"]["poisson_deviance"])) < 0.01

    # Solvency II Conformal Reserve Adequacy on 675 disjoint 1,000-policy sub-portfolios
    for key in ("conformal_reserve_adequacy_freq", "conformal_reserve_adequacy_pp"):
        c = summary[key]
        assert c["n_oos_subportfolios"] >= 600
        assert 0.87 <= c["reserve_adequacy_90pct"] <= 0.96
        assert 0.92 <= c["reserve_adequacy_95pct"] <= 0.99
