"""
Official European Motor Third-Party Liability Actuarial Benchmark Loaders
(OpenML 41214 freMTPL2freq: 678,013 policies + OpenML 41215 freMTPL2sev: 26,639 claims)
following the canonical Swiss Association of Actuaries / Wuthrich (2020) protocol:
  - Exact Exposure cap: min(Exposure, 1.0)
  - Exact ClaimNb cap:  min(ClaimNb, 4)
  - Exact Policy-ID join to freMTPL2sev (capped at EUR 200,000 for heavy-tail Tweedie stability,
    while recording raw uncapped totals transparently)
  - Strict 5-fold Policy-ID-disjoint stratified CV (0 policy overlaps across all folds)

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

NUM_COLS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "LogDensity"]
CAT_COLS = ["Area", "VehBrand", "VehGas", "Region"]
SEV_CAP_EUR = 200000.0


@dataclass
class ActuarialDataset:
    idpol: np.ndarray               # (N,) unique policy IDs
    X_df: pd.DataFrame              # (N, 9) clean raw features (stateless row transforms only)
    claim_nb: np.ndarray            # (N,) ClaimNb capped at 4 (Wuthrich canonical)
    exposure: np.ndarray            # (N,) Exposure capped at 1.0 (Wuthrich canonical)
    total_claim_eur: np.ndarray     # (N,) aggregated claim severity per policy (capped at EUR 200k per claim)
    pure_premium_rate: np.ndarray   # (N,) total_claim_eur / exposure (target for Tweedie with weight=exposure)
    folds: np.ndarray               # (N,) strict policy-ID-disjoint fold IDs in {0..4}
    sev_df: pd.DataFrame            # (M_sev,) matched positive-claim policies for severity modeling
    raw_stats: Dict[str, object]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_actuarial_manifest(data_dir: Path = DATA_DIR) -> Dict[str, Dict[str, object]]:
    manifest = {}
    for p in sorted(data_dir.glob("*.parquet")):
        manifest[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    out = data_dir / "manifest_sha256.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_fremtpl2_dataset(data_dir: Path = DATA_DIR, n_splits: int = 5, seed: int = 42) -> ActuarialDataset:
    freq = pd.read_parquet(data_dir / "freMTPL2freq.parquet").copy()
    sev = pd.read_parquet(data_dir / "freMTPL2sev.parquet").copy()

    # Exact canonical Wuthrich (2020) cleaning (stateless row-wise only!)
    freq["IDpol"] = freq["IDpol"].astype(np.int64)
    sev["IDpol"] = sev["IDpol"].astype(np.int64)
    assert freq["IDpol"].nunique() == len(freq), "IDpol must be unique in freMTPL2freq"

    raw_total_claims = int(freq["ClaimNb"].sum())
    raw_total_sev_eur = float(sev["ClaimAmount"].sum())

    freq["Exposure"] = np.clip(freq["Exposure"].astype(np.float64), 1e-4, 1.0)
    freq["ClaimNb"] = np.minimum(freq["ClaimNb"].astype(np.int64), 4)
    sev["ClaimAmountCapped"] = np.minimum(sev["ClaimAmount"].astype(np.float64), SEV_CAP_EUR)

    # Aggregate claim severities strictly by IDpol
    sev_agg = sev.groupby("IDpol", as_index=False).agg(
        TotalClaimEUR=("ClaimAmountCapped", "sum"),
        MatchedClaimCount=("ClaimAmountCapped", "count"),
    )
    df = freq.merge(sev_agg, on="IDpol", how="left")
    df["TotalClaimEUR"] = df["TotalClaimEUR"].fillna(0.0).astype(np.float64)
    # Wuthrich consistency: policies with ClaimNb > 0 but missing in sev table have TotalClaimEUR = 0.0
    df["PurePremiumRate"] = df["TotalClaimEUR"] / df["Exposure"]

    # Stateless row-wise feature cleaning (0 global statistics -> bit-exact row invariance!)
    X_df = pd.DataFrame(index=df.index)
    X_df["VehPower"] = df["VehPower"].astype(np.float64)
    X_df["VehAge"] = np.minimum(df["VehAge"].astype(np.float64), 25.0)
    X_df["DrivAge"] = np.minimum(df["DrivAge"].astype(np.float64), 90.0)
    X_df["BonusMalus"] = np.clip(df["BonusMalus"].astype(np.float64), 50.0, 230.0)
    X_df["LogDensity"] = np.log(np.maximum(df["Density"].astype(np.float64), 1.0))
    for col in CAT_COLS:
        # Clean stray quotes (e.g., "'Regular'" -> "Regular")
        X_df[col] = df[col].astype(str).str.strip().str.strip("'").astype("category")

    # Strict 5-fold policy-ID-disjoint stratified split by (has_claim, Region)
    strat_key = (df["ClaimNb"] > 0).astype(str) + "_" + X_df["Region"].astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=np.int32)
    for k, (_, val_idx) in enumerate(skf.split(df, strat_key)):
        folds[val_idx] = k

    # Severity subset: policies with positive observed claim severity (inherits exact policy folds!)
    pos_mask = df["TotalClaimEUR"] > 0.0
    sev_df = X_df.loc[pos_mask].copy()
    sev_df["IDpol"] = df.loc[pos_mask, "IDpol"].to_numpy()
    sev_df["Fold"] = folds[pos_mask]
    sev_df["ClaimCount"] = np.maximum(df.loc[pos_mask, "MatchedClaimCount"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    sev_df["AvgSeverityEUR"] = df.loc[pos_mask, "TotalClaimEUR"].to_numpy(dtype=np.float64) / sev_df["ClaimCount"].to_numpy()
    sev_df["TotalClaimEUR"] = df.loc[pos_mask, "TotalClaimEUR"].to_numpy(dtype=np.float64)

    raw_stats = {
        "n_policies": int(len(df)),
        "n_unique_idpol": int(df["IDpol"].nunique()),
        "total_exposure_years": float(df["Exposure"].sum()),
        "total_claims_raw": raw_total_claims,
        "total_claims_capped4": int(df["ClaimNb"].sum()),
        "empirical_claim_frequency": float(df["ClaimNb"].sum() / df["Exposure"].sum()),
        "n_sev_rows_raw": int(len(sev)),
        "n_policies_with_positive_sev": int(pos_mask.sum()),
        "total_sev_eur_raw": raw_total_sev_eur,
        "total_sev_eur_capped200k": float(df["TotalClaimEUR"].sum()),
        "empirical_pure_premium_eur": float(df["TotalClaimEUR"].sum() / df["Exposure"].sum()),
        "sev_cap_eur": SEV_CAP_EUR,
    }

    return ActuarialDataset(
        idpol=df["IDpol"].to_numpy(dtype=np.int64),
        X_df=X_df,
        claim_nb=df["ClaimNb"].to_numpy(dtype=np.float64),
        exposure=df["Exposure"].to_numpy(dtype=np.float64),
        total_claim_eur=df["TotalClaimEUR"].to_numpy(dtype=np.float64),
        pure_premium_rate=df["PurePremiumRate"].to_numpy(dtype=np.float64),
        folds=folds,
        sev_df=sev_df.reset_index(drop=True),
        raw_stats=raw_stats,
    )


if __name__ == "__main__":
    m = write_actuarial_manifest()
    ds = load_fremtpl2_dataset()
    print(f"Manifest saved ({len(m)} official OpenML parquet files).")
    for k, v in ds.raw_stats.items():
        print(f"  {k:32s}: {v}")
