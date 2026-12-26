"""
Canonical Swiss Actuarial Science & Solvency II Evaluation Metrics:
  - Exact Out-of-Sample Poisson Deviance (Wuthrich 2020 Swiss Actuarial Association scale: 100 * mean deviance)
  - Exact Gamma Deviance (Severity) & Compound Tweedie Deviance (p = 1.5, Pure Premium)
  - Exposure-Weighted Ordered Lorenz Curve & Normalized Gini Index (Frees-Meyers-Cummings 2014)
  - Portfolio Balance Property / Autocalibration Error (Denuit-Charpentier-Trufin 2021 ASTIN Bulletin)
  - Paired Diebold-Mariano / Wilcoxon Deviance Significance & Double-Lift Decile Diagnostics
  - Solvency II Conformal Claims-Reserve Adequacy (90%, 95%, 99.5% Sub-Portfolio VaR Coverage)

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def poisson_deviance(y_true: np.ndarray, mu_pred: np.ndarray) -> float:
    """
    Exact Mean Poisson Deviance: (2 / N) * sum_i [ y_i * log(y_i / mu_i) - (y_i - mu_i) ]
    Note: Wuthrich (2020) often displays 100 * mean_deviance (e.g., ~24.0 for freMTPL2freq).
    """
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.maximum(np.asarray(mu_pred, dtype=np.float64), 1e-12)
    term = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu)
    return float(2.0 * np.mean(term))


def poisson_deviance_per_policy(y_true: np.ndarray, mu_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.maximum(np.asarray(mu_pred, dtype=np.float64), 1e-12)
    return 2.0 * (np.where(y > 0.0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu))


def gamma_deviance(y_true: np.ndarray, mu_pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Exact Weighted Mean Gamma Deviance: 2 * mean_w [ (y - mu)/mu - log(y/mu) ]."""
    y = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-8)
    mu = np.maximum(np.asarray(mu_pred, dtype=np.float64), 1e-8)
    d = 2.0 * ((y - mu) / mu - np.log(y / mu))
    if weights is None:
        return float(np.mean(d))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.sum(w * d) / max(float(np.sum(w)), 1e-12))


def tweedie_deviance(
    y_rate: np.ndarray,
    mu_rate: np.ndarray,
    exposure: np.ndarray,
    p: float = 1.5,
) -> float:
    """
    Exact Exposure-Weighted Tweedie Deviance (p = 1.5) for Annual Pure Premium Rate (y_i = Loss_i / Exp_i):
      d_p(y, mu) = 2 * [ y^(2-p)/((1-p)(2-p)) - y * mu^(1-p)/(1-p) + mu^(2-p)/(2-p) ]
    Weighted by policy exposure w_i = Exposure_i.
    """
    y = np.maximum(np.asarray(y_rate, dtype=np.float64), 0.0)
    mu = np.maximum(np.asarray(mu_rate, dtype=np.float64), 1e-8)
    w = np.asarray(exposure, dtype=np.float64)
    t1 = np.where(y > 0.0, np.power(np.maximum(y, 1e-12), 2.0 - p) / ((1.0 - p) * (2.0 - p)), 0.0)
    t2 = -y * np.power(mu, 1.0 - p) / (1.0 - p)
    t3 = np.power(mu, 2.0 - p) / (2.0 - p)
    d = 2.0 * (t1 + t2 + t3)
    return float(np.sum(w * d) / max(float(np.sum(w)), 1e-12))


def tweedie_deviance_per_policy(
    y_rate: np.ndarray,
    mu_rate: np.ndarray,
    exposure: np.ndarray,
    p: float = 1.5,
) -> np.ndarray:
    y = np.maximum(np.asarray(y_rate, dtype=np.float64), 0.0)
    mu = np.maximum(np.asarray(mu_rate, dtype=np.float64), 1e-8)
    w = np.asarray(exposure, dtype=np.float64)
    t1 = np.where(y > 0.0, np.power(np.maximum(y, 1e-12), 2.0 - p) / ((1.0 - p) * (2.0 - p)), 0.0)
    t2 = -y * np.power(mu, 1.0 - p) / (1.0 - p)
    t3 = np.power(mu, 2.0 - p) / (2.0 - p)
    return 2.0 * w * (t1 + t2 + t3)


def lorenz_gini(
    y_total: np.ndarray,
    pred_rate: np.ndarray,
    exposure: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Exact Exposure-Weighted Normalized Gini Index (Frees, Meyers & Cummings 2014):
    Orders policies from lowest to highest predicted risk rate (pred_rate), computes
    exposure-weighted Lorenz curve of cumulative losses vs cumulative exposure, and returns
    Normalized Gini = Gini(model) / Gini(oracle_rate).
    """
    y = np.asarray(y_total, dtype=np.float64)
    exp = np.asarray(exposure, dtype=np.float64)
    rate = np.asarray(pred_rate, dtype=np.float64)

    def _raw_gini(score: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        order = np.argsort(score, kind="mergesort")
        cum_exp = np.cumsum(exp[order]) / max(float(np.sum(exp)), 1e-12)
        cum_loss = np.cumsum(y[order]) / max(float(np.sum(y)), 1e-12)
        # Trapezoidal area under Lorenz curve (prepend 0,0)
        x = np.concatenate([[0.0], cum_exp])
        z = np.concatenate([[0.0], cum_loss])
        area = float(np.trapezoid(z, x))
        gini = 1.0 - 2.0 * area
        # Downsample Lorenz curve to 101 grid points for plotting
        grid = np.linspace(0.0, 1.0, 101)
        lz_grid = np.interp(grid, x, z)
        return gini, grid, lz_grid

    g_mod, grid, lz_mod = _raw_gini(rate)
    g_opt, _, _ = _raw_gini(y / np.maximum(exp, 1e-12))
    norm_gini = g_mod / max(g_opt, 1e-12)
    return float(norm_gini), grid, lz_mod


def portfolio_balance_error(y_total: np.ndarray, pred_total: np.ndarray) -> float:
    """Relative Portfolio Balance Property Error: |sum(pred) - sum(y)| / sum(y)."""
    sy = float(np.sum(y_total))
    sp = float(np.sum(pred_total))
    return float(abs(sp - sy) / max(sy, 1e-12))


def double_lift_deciles(
    y_total: np.ndarray,
    exposure: np.ndarray,
    pred_model_total: np.ndarray,
    pred_ref_total: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, list]:
    """
    Canonical Actuarial Double-Lift Chart (Model vs Reference GLM):
    Sorts policies by ratio (pred_model / pred_ref) into n_bins equal-exposure deciles
    and compares observed loss rate vs Model vs Reference GLM in each decile.
    """
    ratio = np.asarray(pred_model_total, dtype=np.float64) / np.maximum(np.asarray(pred_ref_total, dtype=np.float64), 1e-12)
    order = np.argsort(ratio, kind="mergesort")
    cum_exp = np.cumsum(exposure[order]) / float(np.sum(exposure))
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    obs_rates, mod_rates, ref_rates, ratios_mean = [], [], [], []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (cum_exp >= lo) & (cum_exp <= hi if b == n_bins - 1 else cum_exp < hi)
        idx = order[mask]
        e_sum = max(float(np.sum(exposure[idx])), 1e-12)
        obs_rates.append(float(np.sum(y_total[idx]) / e_sum))
        mod_rates.append(float(np.sum(pred_model_total[idx]) / e_sum))
        ref_rates.append(float(np.sum(pred_ref_total[idx]) / e_sum))
        ratios_mean.append(float(np.mean(ratio[idx])))

    return {
        "decile": list(range(1, n_bins + 1)),
        "mean_ratio_model_over_glm": ratios_mean,
        "observed_rate": obs_rates,
        "model_rate": mod_rates,
        "glm_rate": ref_rates,
    }


def paired_deviance_ztest(dev_model: np.ndarray, dev_base: np.ndarray) -> Dict[str, float]:
    """Large-sample paired z-test on per-policy deviance difference (base - model > 0 means model wins)."""
    diff = np.asarray(dev_base, dtype=np.float64) - np.asarray(dev_model, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(max(n, 1)))
    z = mean_d / max(se, 1e-18)
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "mean_deviance_reduction": mean_d,
        "z_stat": float(z),
        "p_value_two_sided": p_two,
    }


def conformal_reserve_adequacy_audit(
    y_total: np.ndarray,
    pred_total: np.ndarray,
    folds: np.ndarray,
    block_size: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Solvency II Conformal Claims-Reserve Adequacy Audit:
    Partitions each held-out validation fold into disjoint non-overlapping 1,000-policy
    sub-portfolios. Using strictly training-fold sub-portfolios (4 folds) to calibrate
    one-sided conformal reserve cushion q_{1-alpha} on relative aggregate loss ratio
    (Sum(Y_block) - Sum(Pred_block)) / sqrt(Sum(Pred_block^2)), evaluates empirical
    out-of-sample reserve adequacy on held-out validation sub-portfolios at 90%, 95%, and 99%!
    """
    rng = np.random.default_rng(seed)
    n_folds = int(np.max(folds)) + 1

    # Partition each fold into disjoint blocks of size block_size
    fold_blocks: Dict[int, list] = {}
    for f in range(n_folds):
        idx = np.where(folds == f)[0]
        perm = rng.permutation(idx)
        n_blk = len(perm) // block_size
        blks = []
        for b in range(n_blk):
            bi = perm[b * block_size:(b + 1) * block_size]
            obs_s = float(np.sum(y_total[bi]))
            pred_s = float(np.sum(pred_total[bi]))
            scale = max(float(np.sqrt(np.sum(pred_total[bi] ** 2))), 1e-6)
            blks.append((obs_s, pred_s, scale, (obs_s - pred_s) / scale))
        fold_blocks[f] = blks

    cov90, cov95, cov99 = [], [], []
    cushion95_rel = []
    total_val_blocks = 0
    for f in range(n_folds):
        cal_scores = np.array([b[3] for g in range(n_folds) if g != f for b in fold_blocks[g]], dtype=np.float64)
        n_c = len(cal_scores)
        q90 = float(np.quantile(cal_scores, min(0.90 * (1.0 + 1.0 / n_c), 0.999)))
        q95 = float(np.quantile(cal_scores, min(0.95 * (1.0 + 1.0 / n_c), 0.999)))
        q99 = float(np.quantile(cal_scores, min(0.99 * (1.0 + 1.0 / n_c), 0.9999)))
        for obs_s, pred_s, scale, _ in fold_blocks[f]:
            total_val_blocks += 1
            cov90.append(float(obs_s <= pred_s + q90 * scale))
            cov95.append(float(obs_s <= pred_s + q95 * scale))
            cov99.append(float(obs_s <= pred_s + q99 * scale))
            cushion95_rel.append((q95 * scale) / max(pred_s, 1e-6))

    return {
        "block_size_policies": int(block_size),
        "n_oos_subportfolios": int(total_val_blocks),
        "reserve_adequacy_90pct": float(np.mean(cov90)),
        "reserve_adequacy_95pct": float(np.mean(cov95)),
        "reserve_adequacy_99pct": float(np.mean(cov99)),
        "mean_95pct_reserve_cushion_pct": float(np.mean(cushion95_rel) * 100.0),
    }
