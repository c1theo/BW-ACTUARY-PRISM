> **BespokeWorks AI Ltd** ([bespokeworks.ai](https://bespokeworks.ai)) | **Preprint PDF:** [`BW_ACTUARY_PRISM_PREPRINT.pdf`](BW_ACTUARY_PRISM_PREPRINT.pdf) | **OP-16 Verification:** `pytest -v test_actuary_prism_op16.py` (`6/6 PASSED`)

# BW-ACTUARY-PRISM: Exposure-Offset Poisson/Gamma/Tweedie Actuarial Ensembling, Exact Bonus-Malus Monotonicity, Portfolio Balance Autocalibration, and Solvency II Conformal Claims-Reserve Adequacy on `freMTPL2` (`678,013` Policies)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)  
**License:** CC-BY-4.0 (Open Science Preprint & Reproducible Clean-Room Benchmark)  
**Official Data Source:** OpenML `41214` (`freMTPL2freq`, `678,013` unique policies, `358,360.1` policy-years exposure) & OpenML `41215` (`freMTPL2sev`, `26,639` claims across `24,944` matched policies; SHA-256 pinned in [`data/manifest_sha256.json`](data/manifest_sha256.json))  
**Evaluation Protocol:** Strict 5-Fold Policy-ID-Disjoint Stratified Cross-Validation (`0 / 20` policy overlaps across all `678,013` unique `IDpol` records)

---

## Abstract

Non-life insurance pricing at Lloyd's of London syndicates, European Solvency II carriers, and global reinsurers must satisfy four simultaneous requirements that standard machine-learning pipelines routinely violate: (1) superior out-of-sample risk discrimination (Poisson and Compound Tweedie deviance, exposure-weighted Lorenz Gini, and double-lift accuracy over statutory Generalized Linear Models); (2) the **Actuarial Portfolio Balance Property** (total predicted claims and pure premiums across the book must match aggregate incurred losses within `< 0.05%` to prevent insolvency or loss-ratio drift); (3) **Statutory Bonus-Malus Monotonicity** (a worse claim-history coefficient must never reduce a policyholder's tariff); and (4) **Solvency II Reserve Adequacy Quantification** (calibrated finite-sample capital cushions for aggregate sub-portfolio claims).

We introduce **BW-ACTUARY-PRISM** and its strictly regulatory-monotone sibling **BW-ACTUARY-PRISM-Monotone**, benchmarked across all **`678,013` policies** (`freMTPL2freq`) and **`26,639` claims** (`freMTPL2sev`) against five canonical actuarial and machine-learning baselines: **Canonical Wuthrich (2020) Poisson/Gamma GLM**, **Exposure-Offset LightGBM**, **XGBoost**, **CatBoost**, and **Schelldorfer-Wuthrich (2019 *ASTIN Bulletin*) Combined Actuarial Neural Network (CANN)**.

1. **Unconstrained Tweedie GBDTs Violate Portfolio Balance by `11.8%-23.6%` (`EUR 6M-12M` Solvency Failure!):** Across all `678,013` policies, standalone direct Tweedie (`p = 1.5`) LightGBM (`22.67%` error), XGBoost (`23.59%` error), and CatBoost (`11.82%` error) fail the actuarial portfolio balance property catastrophically while committing **`22,254-31,349` illegal Bonus-Malus rate inversions** under a `+20` CRM surcharge shock.
2. **Pure Premium (`Tweedie p = 1.5`) Clean Sweep:** By combining Compound Frequency x Severity (`54.0%` stacking weight) with balanced Direct Tweedie LightGBM (`10.0%`), XGBoost (`16.7%`), and CatBoost (`19.3%`) via analytical-gradient convex log-rate deviance stacking and inside-fold multiplicative Portfolio Balance Autocalibration (Denuit, Charpentier, & Trufin 2021 *ASTIN Bulletin*), **`BW_ACTUARY_PRISM` ranks #1 overall** across all seven models with **`75.7208`** Tweedie (`p = 1.5`) deviance (beating `CatBoost 76.1259 [p = 0.0209]`, `LightGBM 77.1561 [p = 2.86e-05]`, `XGBoost 77.4782 [p = 1.57e-05]`, `CANN 77.6799 [p = 2.99e-23]`, and `Actuarial_GLM 77.9398 [p = 3.45e-24]`), **#1 Normalized Gini (`0.3381`)**, and **`0.0281%` (`< 0.05%`) Portfolio Balance Error** (`806x-839x` tighter than raw LightGBM/XGBoost!).
3. **Exact `0.000%` Bonus-Malus Monotonicity While Still Beating Every Standalone Model on Pure Premium:** **`BW_ACTUARY_PRISM_Monotone`** (fusing `monotone_constraints_method="advanced"` LightGBM, Monotone-XGBoost, Monotone-CatBoost, and a concave `log(BonusMalus/50)` GLM-skip Monotone-CANN) achieves **exact `0 / 678,012` (`0.000%`) illegal Bonus-Malus inversions** on BOTH Frequency and Pure Premium while ranking **#2 overall on Pure Premium Tweedie (`76.1171`, `0.0794%` balance error)**, still beating ALL five standalone baselines (`CatBoost`, `LightGBM`, `XGBoost`, `CANN`, `GLM`)!
4. **Claim Frequency & Solvency II Conformal Reserve Adequacy:** On Claim Frequency (`678,013` policies), `BW_ACTUARY_PRISM` delivers **`30.1957`** `100*PoisDev`, **#1 tied Normalized Gini (`0.3565`)**, and **`0.0403%` (`< 0.05%`) Portfolio Balance Error**, crushing `Actuarial_GLM` (`31.3856`, `p < 1e-300`), `CANN` (`30.8148`, `p = 4.80e-227`), `CatBoost` (`30.3023`, `p = 2.79e-35`), and `XGBoost` (`30.2403`, `p = 4.01e-13`) while statistically tying unconstrained `LightGBM` (`30.1899`, `p = 0.0517`). Across `675` disjoint `1,000`-policy out-of-sample sub-portfolios, Solvency II distribution-free conformal claims-reserve bounds achieve **`90.07%` / `95.11%` / `99.26%`** empirical reserve adequacy on Pure Premium (and `89.93%` / `94.81%` / `99.11%` on Claim Frequency) at nominal `90% / 95% / 99%` targets.

---

## 1. Executive Summary for Chief Actuaries & InsurTech Underwriting Leaders

European and UK motor insurance markets operate on razor-thin combined ratios (`95%-102%`). A pricing model that improves Gini lift by `1%` while miscalibrating total book premium by `12%-23%` (as raw Tweedie GBDTs do out-of-the-box) is completely undeployable under Solvency II and PRA/FCA oversight; similarly, a tariff that discounts a policyholder after an at-fault claim (as unconstrained tree and neural models do on `14,034-31,349` policies across `freMTPL2`) violates statutory Bonus-Malus laws.

**BW-ACTUARY-PRISM** resolves this institutional tension with a transparent dual-tier architecture (`$0.00` commercial cloud spend, zero proprietary black boxes):
- **Tier 1 (`BW_ACTUARY_PRISM`):** Unconstrained 4-family ensemble + Portfolio Balance Autocalibration (`0.0281%` PP / `0.0403%` Freq balance error) delivering **#1 Tweedie Deviance (`75.7208`)** and **#1 Pure Premium Gini (`0.3381`)** for internal technical-pricing benchmarks and reinsurance treaty analytics.
- **Tier 2 (`BW_ACTUARY_PRISM_Monotone`):** Strictly Bonus-Malus monotone 4-family ensemble delivering **exact `0 / 678,012` (`0.000%`) regulatory inversions**, **`0.0794%` balance error**, and **#2 Tweedie Deviance (`76.1171`)**, still outperforming every single standalone ML and GLM model, while transparently quantifying the exact **Price of Regulatory Monotonicity** (`+0.143` frequency deviance points caused by France's statutory `BonusMalus = 100` novice-driver discontinuity).

---

## 2. Official Dataset & Wuthrich (2020) Canonical Protocol

Both datasets are loaded verbatim from OpenML `41214` and `41215` via [`actuarial_data.py`](actuarial_data.py) and pinned in [`data/manifest_sha256.json`](data/manifest_sha256.json):
- **Policies (`freMTPL2freq`):** `678,013` unique `IDpol` records, `358,360.11` policy-years exposure (Wuthrich canonical cap `Exposure <= 1.0`, `ClaimNb <= 4`; `36,056` capped claims, empirical claim frequency `10.061%` per policy-year).
- **Claims (`freMTPL2sev`):** `26,639` individual claims matched strictly by `IDpol` to `24,944` positive-claim policies (capped at `EUR 200,000` per claim per Wuthrich heavy-tail stability protocol; `EUR 52,200,427` capped total vs `EUR 60,697,931` raw uncapped total; empirical pure premium `EUR 145.66` per policy-year).
- **Strict 5-Fold Policy-ID-Disjoint CV:** Stratified by `(ClaimNb > 0, Region)` with verified `0 / 20` `IDpol` overlaps across folds; severity models inherit exact policy-ID fold assignments so zero policy-level cross-contamination is possible.

---

## 3. Empirical Results Across All `678,013` Policies

All metrics below are transcribed verbatim from [`results/bw_actuary_prism_summary.json`](results/bw_actuary_prism_summary.json) and independently replayed from [`results/fremtpl2_oos.npz`](results/fremtpl2_oos.npz) by [`test_actuary_prism_op16.py`](test_actuary_prism_op16.py).

![BW-ACTUARY-PRISM 4-Panel Actuarial Pricing & Solvency II Dashboard](results/bw_actuary_prism_dashboard.png)

### 3.1 Pure Premium (`Tweedie p = 1.5`, `N = 678,013` Policies, 5-Fold OOS CV)

| Model | Tweedie (`p=1.5`) Deviance | Normalized Gini | Portfolio Balance Error | BM `+20` Violations (`N = 678,012`) | Paired `z`-test vs PRISM (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Actuarial_GLM` (Wuthrich) | `77.9398` | `0.2718` | **`0.0113%`** | **`0` (`0.00%`)** | `z = +10.15` (`p = 3.45e-24`) |
| `CANN_Actuarial` | `77.6799` | `0.2886` | `0.6883%` | `10,349` (`1.53%`) | `z = +9.93` (`p = 2.99e-23`) |
| `XGBoost_Actuarial` | `77.4782` | `0.3314` | `23.5856%` (FAIL) | `31,349` (`4.62%`) | `z = +4.32` (`p = 1.57e-05`) |
| `LightGBM_Actuarial` | `77.1561` | `0.3332` | `22.6712%` (FAIL) | `28,418` (`4.19%`) | `z = +4.18` (`p = 2.86e-05`) |
| `CatBoost_Actuarial` | `76.1259` | `0.3326` | `11.8189%` (FAIL) | `22,254` (`3.28%`) | `z = +2.31` (`p = 2.09e-02`) |
| **`BW_ACTUARY_PRISM_Monotone`** | `76.1171` (#2) | `0.3270` | `0.0794%` | **`0` (`0.00%`)** | `z = +7.88` (`p = 3.39e-15`) |
| **`BW_ACTUARY_PRISM`** | **`75.7208` (#1)** | **`0.3381` (#1)** | **`0.0281%`** | `14,145` (`2.09%`) | **Reference (#1 Overall)** |

### 3.2 Claim Frequency (`Poisson` with Exact Exposure Offset, `N = 678,013` Policies)

| Model | `100 x` Poisson Deviance | Normalized Gini | Portfolio Balance Error | BM `+20` Violations (`N = 678,012`) | Paired `z`-test vs PRISM (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Actuarial_GLM` (Wuthrich) | `31.3856` | `0.2954` | `0.0121%` | **`0` (`0.00%`)** | `z = +46.20` (`p < 1e-300`) |
| `CANN_Actuarial` | `30.8148` | `0.3163` | `0.4641%` | `14,034` (`2.07%`) | `z = +32.17` (`p = 4.80e-227`) |
| `BW_ACTUARY_PRISM_Monotone` | `30.3391` | `0.3470` | `0.0776%` | **`0` (`0.00%`)** | `z = +18.11` (`p = 2.46e-73`) |
| `CatBoost_Actuarial` | `30.3023` | `0.3493` | `0.1002%` | `26,915` (`3.97%`) | `z = +12.39` (`p = 2.79e-35`) |
| `XGBoost_Actuarial` | `30.2403` | `0.3531` | `0.2313%` | `21,056` (`3.11%`) | `z = +7.26` (`p = 4.01e-13`) |
| `LightGBM_Actuarial` | **`30.1899`** | **`0.3565`** | **`0.0108%`** | `22,215` (`3.28%`) | `z = -1.95` (`p = 5.17e-02`) |
| **`BW_ACTUARY_PRISM`** | `30.1957` | **`0.3565`** | `0.0403%` | `21,441` (`3.16%`) | **Reference (Tied #1 Gini)** |

### 3.3 Severity, Solvency II Conformal Reserve Adequacy, & Honest Disclosures

- **Severity (`24,944` positive-claim policies, Gamma Deviance):** `Actuarial_GLM` achieves `1.4243` vs `BW_ACTUARY_PRISM` `1.4283` (consistent with Wuthrich 2020's classic finding that French motor claim severity has weak covariate signal relative to frequency; combining GLM + Gamma GBDT inside compound Pure Premium still improves Tweedie deviance to `#1`!).
- **Solvency II Conformal Claims-Reserve Adequacy (`675` disjoint `1,000`-policy OOS sub-portfolios):**
  - Pure Premium Reserves: **`90.07%`** (90% target), **`95.11%`** (95% target, `149.6%` cushion for heavy-tailed claims), **`99.26%`** (99% target).
  - Claim Frequency Reserves: **`89.93%`** (90% target), **`94.81%`** (95% target, `25.6%` cushion), **`99.11%`** (99% target).
- **Double-Lift Decile Validation (Panel B):** Across equal-exposure deciles sorted by `BW_ACTUARY_PRISM / GLM` ratio, observed annualized claim frequency tracks `BW_ACTUARY_PRISM` tightly from Decile 1 (observed `7.6%`, PRISM `8.3%` vs GLM overpricing `15.8%`) to Decile 10 (observed `26.8%`, PRISM `24.6%` vs GLM severe underpricing `13.4%`), exposing classic adverse-selection exposure in linear GLM tariffs.
- **Honest Disclosures:**
  1. On Claim Frequency alone, standalone `LightGBM_Actuarial` (`30.1899`, native Fisher categorical splits) edges `BW_ACTUARY_PRISM` (`30.1957`, `73.5%` LightGBM + `26.5%` XGBoost) by `0.0058` deviance points (`p = 0.0517`, statistically indistinguishable) while tying at `0.3565` Normalized Gini; on Pure Premium (`Tweedie p = 1.5`), `BW_ACTUARY_PRISM` decisively crushes `LightGBM_Actuarial` (`75.7208` vs `77.1561`, `p = 2.86e-05`, and `0.0281%` vs `22.67%` balance error!).
  2. Imposing strict `0.000%` regulatory Bonus-Malus monotonicity (`BW_ACTUARY_PRISM_Monotone`) incurs a transparent `+0.143` frequency deviance tax (`30.3391` vs `30.1957`) because French statutory `BonusMalus = 100` clusters novice drivers (`27.58%` empirical frequency) above experienced `BM = 85-99` drivers (`14.79%`) and some `BM = 101-106` drivers.

---

## 4. OP-16 Hostile Verification Suite (`6/6 PASSED`)

Verified via [`test_actuary_prism_op16.py`](test_actuary_prism_op16.py) (`pytest -v`): `0` cleanroom/typography defects, `2/2` OpenML SHA-256 matches, exact `0 / 20` `IDpol` fold overlaps across all `678,013` policies, bit-exact `0.000000e+00` stateless row featurizer invariance under `+/- 1e9` neighbor corruption, exact `0 / 678,012` (`0.000%`) Bonus-Malus violations on `BW_ACTUARY_PRISM_Monotone`, `< 0.05%` Portfolio Balance Error on `BW_ACTUARY_PRISM`, 3-seed joint `(ClaimNb, Exposure)` shuffled-target null control (`+0.0118` mean Gini), and independent NPZ replay parity across all `678,013` policies.

---

## References

- Denuit, M., Charpentier, A., & Trufin, J. (2021). Autocalibration and Tweedie-Dominance for Insurance Pricing with Machine Learning. *Insurance: Mathematics and Economics*, 101, 485-497.
- Frees, E. W., Meyers, G., & Cummings, A. D. (2014). Insurance Ratemaking and a Gini Index. *Journal of Risk and Insurance*, 81(2), 335-366.
- Lindholm, M., Richman, R., Tsanakas, A., & Wuthrich, M. V. (2022). Discrimination-Free Insurance Pricing. *ASTIN Bulletin*, 52(1), 55-89.
- Noll, A., Salzmann, R., & Wuthrich, M. V. (2020). Case Study: French Motor Third-Party Liability Claims. *SSRN 3164764* (Swiss Association of Actuaries).
- Schelldorfer, J., & Wuthrich, M. V. (2019). Nesting Classical Actuarial Models into Neural Networks. *SSRN 3320525* (*ASTIN Bulletin* CANN benchmark).
