# Empirical Asset Pricing: CAPM vs. Fama-French 3-Factor vs. 5-Factor

[![Python](https://img.shields.io/badge/python-3.x-blue.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()

Reproducible pipeline testing CAPM, FF3, and FF5 on the 25 Size/Book-to-Market portfolios via time-series regression, GRS joint tests, and Benjamini-Hochberg FDR-corrected alpha significance.

**TL;DR:** CAPM is rejected. FF3 fixes most of it. FF5 barely moves the needle beyond FF3 and is still rejected. See [Final Conclusion](#final-conclusion).

## Contents

- [Data](#data)
- [Descriptive Analysis](#descriptive-analysis)
- [CAPM](#capm)
- [Fama-French 3-Factor Model](#fama-french-3-factor-model)
- [Fama-French 5-Factor Model](#fama-french-5-factor-model)
- [Model Comparison](#model-comparison)
- [Final Conclusion](#final-conclusion)

---

## Data

### Sources — [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

| Dataset | File | Freq | Sample | Obs | Vars |
|---|---|---|---|---:|---:|
| FF3 Factors | `F-F_Research_Data_Factors.csv` | M | 1926-07 – 2026-06 | 1,200 | 4 (Mkt-RF, SMB, HML, RF) |
| FF5 Factors (2×3) | `F-F_Research_Data_5_Factors_2x3.csv` | M | 1963-07 – 2026-06 | 756 | 6 (+RMW, CMA) |
| 25 Portfolios (Size×B/M) | `25_Portfolios_5x5.csv` | M | 1926-07 – 2026-06 | 1,200 | 25 VW portfolios |

FF5 starts later (1963-07) because RMW/CMA are only available from CRSP from that point onward. This difference in sample availability is handled explicitly rather than through silent truncation.

### Pipeline

**01 — Acquisition:** downloads raw ZIP archives into an immutable `data/raw/` directory (skip-if-exists), validates archive integrity, extracts the underlying files, isolates the correct data section for each dataset (monthly, value-weighted returns only), parses `YYYYMM` dates into month-start timestamps, and validates chronological ordering, duplicate dates, French missing-value codes (`-99.99` / `-999`), and complete monthly continuity.

**Result:** zero missing months, zero duplicate dates, and zero French missing-value codes across all three datasets.

**02 — Processing** (independent of Notebook 01's runtime state; re-parses directly from raw files):

1. Standardize dates to month-start timestamps.
2. Convert returns from percentage points to decimal form (`/100`).
3. Construct portfolio excess returns as $R_{i,t}-R_{f,t}$ using the **FF3 risk-free rate**.
4. Construct the common FF3–FF5–portfolio sample covering **1963-07 – 2026-06 (756 months)** for all head-to-head model comparisons in Notebook 07. The full 1926–2026 sample remains available for models estimated independently.
5. **RF consistency check:** compare FF3 `RF` and FF5 `RF` over the overlapping sample. Maximum absolute difference = **0.0**, validating the use of FF3-based excess returns for the FF5 regressions.
6. Persist processed datasets, reload them from disk, and verify expected shapes.

### Processed Datasets

| File | Rows | Cols | Sample | Description |
|---|---:|---:|---|---|
| `ff3_monthly.csv` | 1,200 | 5 | 1926-07 – 2026-06 | Full-sample FF3 factors |
| `ff5_monthly.csv` | 756 | 7 | 1963-07 – 2026-06 | Full-sample FF5 factors |
| `portfolios_monthly.csv` | 1,200 | 26 | 1926-07 – 2026-06 | Raw total returns |
| `portfolios_excess_monthly.csv` | 1,200 | 26 | 1926-07 – 2026-06 | Excess returns using FF3 RF |
| `ff3_common.csv` | 756 | 5 | 1963-07 – 2026-06 | FF3 factors, common window |
| `ff5_common.csv` | 756 | 7 | 1963-07 – 2026-06 | FF5 factors, common window |
| `portfolios_excess_common.csv` | 756 | 26 | 1963-07 – 2026-06 | Excess returns, common window |

---

## Descriptive Analysis

`notebooks/03_descriptive_analysis.ipynb` — no raw acquisition or transformation; loads only from `data/processed/`.

### Returns & Risk

![Portfolio mean returns](figures/03_portfolio_mean_returns.png)

*Figure 1. Annualized mean returns across the 25 Size/Book-to-Market portfolios.*

Returns rise with book-to-market, with the strongest gradient among small firms: **10.22%** for Small/Low-B/M versus **19.42%** for Small/High-B/M.

Annualized volatility is calculated as:

$$\sigma_{\mathrm{annual}}=\sigma_{\mathrm{monthly}}\sqrt{12}$$

The annualized Sharpe ratio is:

$$SR_i=\frac{\overline{R_i-R_f}}{\sigma(R_i-R_f)}\sqrt{12}$$

![Portfolio volatility](figures/03_portfolio_volatility.png)

*Figure 2. Annualized volatility across the 25 Size/Book-to-Market portfolios.*

| Portfolio | Annualized Vol | Sharpe |
|---|---:|---:|
| Small/Low-B/M | 41.11% | 0.17 |
| Big/B/M 2 | 18.13% | — |
| Small/High-B/M | — | 0.51 |

Small/Low-B/M has the highest volatility and lowest Sharpe ratio, while Small/High-B/M has the highest Sharpe ratio among the highlighted portfolios.

### Factor Statistics

Common sample: **1963-07 – 2026-06**.

| Factor | Ann. Mean | Ann. Vol | Ann. Sharpe |
|---|---:|---:|---:|
| Mkt-RF | 7.21% | 15.46% | 0.47 |
| SMB | 2.24% | 10.47% | 0.21 |
| HML | 3.58% | 10.28% | 0.35 |
| RMW | 2.87% | 7.81% | 0.37 |
| CMA | 2.95% | 7.18% | 0.41 |

All five factors have positive mean premiums over the common sample. These are descriptive statistics only and do not establish that the factors price the portfolios.

![Factor correlation matrix](figures/03_factor_correlation.png)

*Figure 3. Correlation matrix of the five Fama-French factors over the common sample.*

Notable factor correlations include HML–CMA at **+0.68**, SMB–RMW at **−0.33**, and Mkt-RF–CMA at **−0.36**.

### Rolling Factor Premia

The rolling 12-month factor return compounds the preceding 12 monthly returns:

$$R_t^{(12)}=\prod_{j=0}^{11}(1+R_{t-j})-1$$

![Rolling 12-month factor returns](figures/03_rolling_12m_fama_french_factors.png)

*Figure 4. Rolling 12-month cumulative returns for the Fama-French factors.*

### Distributional Diagnostics

Portfolio excess returns display positive skewness and substantial excess kurtosis, particularly among small portfolios.

Small/Low-B/M has skewness of approximately **3.10** and excess kurtosis of approximately **33.35**.

Across all 25 portfolios:

- Mean skewness ≈ **1.42**
- Mean excess kurtosis ≈ **17.47**

![Portfolio excess-return correlation](figures/03_portfolio_excess_return_correlation.png)

*Figure 5. Correlation matrix of excess returns across the 25 Size/Book-to-Market portfolios.*

Mean pairwise correlation across the 25 portfolios is **0.84**, with a range of **0.64–0.95**.

This high cross-sectional correlation is relevant for the GRS test, which evaluates whether all 25 portfolio alphas are jointly zero.

### Beta vs. Return

This is a descriptive diagnostic rather than a formal CAPM test.

Market beta is defined as:

$$\beta_i=\frac{\mathrm{Cov}(R_i-R_f,Mkt-RF)}{\mathrm{Var}(Mkt-RF)}$$

![Average excess returns vs. market beta](figures/03_portfolio_returns_vs_market_beta.png)

*Figure 6. Average portfolio excess returns plotted against market beta.*

The cross-sectional beta–return relationship is **weak**, motivating the formal CAPM test in Notebook 04.

### Takeaways

1. Strong book-to-market return gradient, especially among small firms.
2. Strong size dimension in volatility.
3. All five FF factors have positive mean premiums over the common sample.
4. HML/CMA is the most highly correlated factor pair (≈0.68).
5. The 25 portfolios are highly cross-correlated (mean ≈0.84), which matters for GRS.
6. Small-portfolio excess returns exhibit substantial skewness and excess kurtosis.
7. The beta–return relationship is weak, placing CAPM under descriptive suspicion before the formal test.

---

## CAPM

`notebooks/04_capm.ipynb` — 25 portfolios, common sample (July 1963–June 2026), for direct comparability with FF3 and FF5.

The CAPM regression is:

$$R_{i,t}-R_{f,t}=\alpha_i+\beta_i(Mkt-RF)_t+\varepsilon_{i,t}$$

The pricing restriction is $H_0:\alpha_i=0$ for every portfolio.

OLS with **Newey-West HAC (12-lag)** inference is used throughout.

### Pricing Errors

![CAPM alpha estimates](figures/04_capm_alpha_estimates.png)

*Figure 7. CAPM alpha estimates for the 25 Size/Book-to-Market portfolios.*

| Metric | Value |
|---|---:|
| Mean α | 0.112% |
| Mean absolute α | 0.198% |
| Minimum α | −0.522% (Small/Low-B/M) |
| Maximum α | 0.473% (Small/High-B/M) |

### Time-Series Fit

| Metric | Value |
|---|---:|
| Mean $R^2$ | 0.734 |
| Median $R^2$ | 0.745 |
| Mean adjusted $R^2$ | 0.734 |
| Range | 0.575 (Small/HiBM) – 0.883 (Big/LoBM) |

High $R^2$ does not imply good pricing. Explanatory power and pricing accuracy are distinct questions.

### Market Beta by Size

| Group | β Range |
|---|---:|
| Small | 1.064 – 1.416 |
| ME2 | 1.015 – 1.378 |
| ME3 | 0.996 – 1.306 |
| ME4 | 0.984 – 1.192 |
| Big | 0.859 – 1.002 |

The market beta exhibits a monotonic size gradient, with all estimates precisely estimated.

### GRS Joint Test

The GRS null is:

$$H_0:\alpha_1=\alpha_2=\cdots=\alpha_{25}=0$$

With $T=756$, $N=25$, and $K=1$:

| GRS | Value |
|---|---:|
| Statistic | **4.1699** |
| df | 25, 730 |
| p-value | $9.40\times10^{-11}$ |

**Rejected.**

### Verdict

| Metric | Value |
|---|---:|
| Mean absolute α | 0.198% |
| Mean $R^2$ | 0.734 |
| GRS | 4.1699 |
| GRS p-value | $9.40\times10^{-11}$ |
| Joint zero-alpha | **Rejected** |

CAPM explains a substantial fraction of return variation but **fails to price** the 25 portfolios.

---

## Fama-French 3-Factor Model

`notebooks/05_fama_french_3_factor.ipynb` — adds SMB and HML. Same portfolios, same common sample, and same HAC(12) inference.

The FF3 regression is:

$$R_{i,t}-R_{f,t}=\alpha_i+\beta_{MKT,i}(Mkt-RF)_t+\beta_{SMB,i}SMB_t+\beta_{HML,i}HML_t+\varepsilon_{i,t}$$

The pricing restriction remains $H_0:\alpha_i=0$ for every portfolio.

### Pricing Errors

![FF3 alpha estimates](figures/05_ff3_alpha_estimates.png)

*Figure 8. FF3 alpha estimates for the 25 Size/Book-to-Market portfolios.*

| Metric | Value |
|---|---:|
| Mean α | −0.022% |
| Mean absolute α | **0.087%** ↓ from 0.198% |
| Minimum α | −0.465% |
| Maximum α | 0.173% |

### Time-Series Fit

| Model | Mean $R^2$ | Mean adjusted $R^2$ |
|---|---:|---:|
| CAPM | 0.734 | 0.734 |
| FF3 | **0.910** | **0.910** |

Median $R^2$ ≈ 0.917, max ≈ 0.954.

### Factor Loadings

| Portfolio | MKT β | SMB β | HML β |
|---|---:|---:|---:|
| Small Low-B/M | 1.105 | 1.400 | −0.262 |
| Small High-B/M | 0.945 | 1.101 | 0.695 |
| Big Low-B/M | 0.987 | −0.233 | −0.357 |
| Big High-B/M | 1.140 | −0.113 | 0.830 |

The estimated loadings are consistent with portfolio construction: smaller firms have higher SMB exposure, while higher book-to-market portfolios have higher HML exposure.

### Multiple Testing — Benjamini-Hochberg

| | Count |
|---|---:|
| Total tests | 25 |
| Raw significant (5%) | 6 |
| **BH significant (5%)** | **3** |

| Portfolio | α | HAC p | BH p |
|---|---:|---:|---:|
| Small LoBM | −0.465% | <0.001 | <0.001 |
| Big LoBM | 0.163% | <0.001 | 0.002 |
| ME5 BM4 | −0.229% | 0.003 | 0.022 |

### GRS Joint Test

With $T=756$, $N=25$, and $K=3$:

| GRS | Value |
|---|---:|
| Statistic | **3.6098** |
| df | 25, 728 |
| p-value | $1.10\times10^{-8}$ |

**Rejected**, but improved relative to CAPM.

### CAPM vs. FF3

| Metric | CAPM | FF3 |
|---|---:|---:|
| Mean absolute α | 0.198% | **0.087%** |
| Mean $R^2$ | 0.734 | **0.910** |
| GRS | 4.1699 | **3.6098** |
| Joint zero-alpha | Rejected | Rejected |

### Verdict

FF3 represents a major improvement over CAPM:

- Mean absolute α falls from **0.198% to 0.087%**.
- Mean $R^2$ rises from **0.734 to 0.910**.
- Only **3 of 25** alphas remain BH-significant at the 5% level.
- The GRS statistic falls from **4.1699 to 3.6098**.

**Still rejected by GRS.**

---

## Fama-French 5-Factor Model

`notebooks/06_fama_french_5_factor.ipynb` — adds RMW and CMA. Same sample, portfolios, and HAC(12) inference.

The FF5 regression is:

$$R_{i,t}-R_{f,t}=\alpha_i+\beta_{MKT,i}(Mkt-RF)_t+\beta_{SMB,i}SMB_t+\beta_{HML,i}HML_t+\beta_{RMW,i}RMW_t+\beta_{CMA,i}CMA_t+\varepsilon_{i,t}$$

The pricing restriction remains $H_0:\alpha_i=0$ for every portfolio.

### Pricing Errors

![FF5 alpha estimates](figures/06_ff5_alpha_estimates.png)

*Figure 9. FF5 alpha estimates for the 25 Size/Book-to-Market portfolios.*

| Metric | Value |
|---|---:|
| Mean α | −0.013% |
| Mean absolute α | **0.087%** (≈ unchanged vs. FF3) |
| Minimum α | −0.275% |
| Maximum α | 0.161% |

### Time-Series Fit

| Model | Mean $R^2$ | Median $R^2$ |
|---|---:|---:|
| CAPM | 0.734 | 0.745 |
| FF3 | 0.910 | 0.917 |
| FF5 | **0.916** | **0.924** |

Mean adjusted $R^2$ increases from 0.910 under FF3 to 0.916 under FF5.

### Factor Loadings

| Portfolio | MKT | SMB | HML | RMW | CMA |
|---|---:|---:|---:|---:|---:|
| Small LoBM | 1.060 | 1.267 | −0.412 | −0.510 | −0.098 |
| Small HiBM | 0.963 | 1.082 | 0.412 | −0.004 | 0.244 |
| Big LoBM | 0.989 | −0.191 | −0.295 | 0.170 | −0.077 |
| Big HiBM | 1.080 | −0.161 | 1.051 | −0.293 | −0.423 |

### Multiple Testing — Benjamini-Hochberg

| | Count |
|---|---:|
| Total tests | 25 |
| Raw significant (5%) | 6 |
| **BH significant (5%)** | **4** |

| Portfolio | α | HAC p | BH p |
|---|---:|---:|---:|
| Small LoBM | −0.275% | <0.001 | 0.005 |
| ME1 BM4 | 0.161% | 0.005 | 0.029 |
| Big LoBM | 0.123% | 0.004 | 0.029 |
| ME5 BM4 | −0.245% | 0.001 | 0.016 |

FF5 has more BH-significant alphas than FF3 (4 vs. 3), despite having the same mean absolute alpha.

### GRS Joint Test

With $T=756$, $N=25$, and $K=5$:

| GRS | Value |
|---|---:|
| Statistic | **3.2269** |
| df | 25, 726 |
| p-value | $2.61\times10^{-7}$ |

**Rejected** — FF5 has the lowest GRS statistic of the three models, but remains statistically rejected.

### CAPM vs. FF3 vs. FF5

| Metric | CAPM | FF3 | FF5 |
|---|---:|---:|---:|
| Mean absolute α | 0.198% | 0.087% | **0.087%** |
| Mean $R^2$ | 0.734 | 0.910 | **0.916** |
| BH-significant α | — | 3 | **4** |
| GRS | 4.1699 | 3.6098 | **3.2269** |
| Joint zero-alpha | Rejected | Rejected | Rejected |

### Verdict

FF5 provides the strongest overall statistical fit, but the incremental improvement over FF3 is small:

- Mean absolute α is essentially unchanged.
- Mean $R^2$ increases by only **0.6 percentage points**.
- Mean residual volatility falls only modestly.
- BH-significant alphas increase from **3 to 4**.
- GRS remains decisively rejected.

**FF5 improves explanatory power and residual risk modestly, but does not fundamentally change the pricing result established by FF3.**

---

## Model Comparison

`notebooks/07_model_comparison.ipynb` — uses validated outputs from Notebooks 04–06 without re-estimation. All three models use the same 25 portfolios and the same July 1963–June 2026 sample.

### Pricing Errors

![Portfolio-level alpha comparison](figures/07_1_alpha_heatmaps.png)

*Figure 10. Portfolio-level alpha estimates across CAPM, FF3, and FF5.*

| Model | Mean α | Median α | Mean absolute α | Max absolute α |
|---|---:|---:|---:|---:|
| CAPM | 0.112% | 0.113% | 0.198% | 0.522% |
| FF3 | −0.022% | −0.017% | **0.087%** | 0.465% |
| FF5 | −0.013% | −0.012% | **0.087%** | 0.275% |

![ECDF of absolute pricing errors](figures/07_1_alpha_ecdf.png)

*Figure 11. Empirical cumulative distribution functions of absolute portfolio-level pricing errors.*

![Pairwise portfolio-level comparisons](figures/07_1_pairwise_portfolio_alpha_comparisons.png)

*Figure 12. Pairwise comparisons of portfolio-level alpha estimates across CAPM, FF3, and FF5.*

The CAPM → FF3 improvement is broad-based across the distribution of pricing errors. The FF3 → FF5 shift is considerably smaller.

### Explanatory Power

| Model | Mean $R^2$ | Mean adjusted $R^2$ |
|---|---:|---:|
| CAPM | 73.42% | 73.42% |
| FF3 | 91.00% | 91.00% |
| FF5 | **91.64%** | **91.62%** |

| Transition | Mean $R^2$ Gain | Mean adjusted $R^2$ Gain |
|---|---:|---:|
| CAPM → FF3 | **+17.58 pp** | **+17.58 pp** |
| CAPM → FF5 | +18.22 pp | +18.20 pp |
| FF3 → FF5 | **+0.64 pp** | **+0.62 pp** |

FF3 captures almost all of the improvement in explanatory power beyond CAPM. FF5 adds only a small incremental gain.

### Residual Risk

| Model | Mean Resid. Vol | Median Resid. Vol |
|---|---:|---:|
| CAPM | 2.94% | — |
| FF3 | 1.66% | — |
| FF5 | **1.60%** | — |

![Pairwise residual-volatility comparisons](figures/07_2_pairwise_residual_volatility_comparisons.png)

*Figure 13. Pairwise comparison of residual volatility across CAPM, FF3, and FF5.*

![Cross-sectional residual-risk reduction](figures/07_3_cross_sectional_residual_risk_reduction.png)

*Figure 14. Cross-sectional reduction in residual risk as additional factors are introduced.*

CAPM → FF3 reduces mean residual volatility by **1.28 percentage points**.

FF3 → FF5 reduces it by only another **0.06 percentage points**.

### Multiple Testing

| Model | Raw Sig. (5%) | Share |
|---|---:|---:|
| CAPM | 7 | 28% |
| FF3 | 6 | 24% |
| FF5 | 6 | 24% |

| Model | Raw | BH | Removed by BH |
|---|---:|---:|---:|
| FF3 | 6 | **3** | 3 |
| FF5 | 6 | **4** | 2 |

**FF3 → FF5 significance transition:**

| Status | Portfolios |
|---|---:|
| Significant under both | 3 |
| FF3 only | 0 |
| FF5 only | 1 |
| Neither | 21 |

RMW/CMA do not eliminate any FF3-surviving alpha. Instead, they add one new BH-significant portfolio. This provides evidence against FF5 as a uniform improvement in pricing performance.

### GRS Joint Test — All Three Models

The GRS null is:

$$H_0:\alpha_1=\alpha_2=\cdots=\alpha_{25}=0$$

| Model | GRS | df | p-value |
|---|---:|---:|---:|
| CAPM | 4.170 | 25, 730 | $9.40\times10^{-11}$ |
| FF3 | 3.610 | 25, 728 | $1.10\times10^{-8}$ |
| FF5 | **3.227** | 25, 726 | $2.61\times10^{-7}$ |

The GRS statistic declines monotonically:

$$4.170\rightarrow3.610\rightarrow3.227$$

However, **all three models remain rejected**.

### Incremental Contribution

| Transition | Mean $R^2$ Gain | Mean adjusted $R^2$ Gain | Mean absolute α Change | GRS Change |
|---|---:|---:|---:|---:|
| CAPM → FF3 | +17.58 pp | +17.58 pp | −0.111 pp | −0.560 |
| FF3 → FF5 | +0.64 pp | +0.62 pp | ≈0 | −0.383 |

The CAPM → FF3 transition is the dominant improvement.

The FF3 → FF5 transition is substantially smaller.

### Portfolio-Level Winner

For each portfolio, the model with the smallest absolute alpha is identified.

| Model | Wins | Share |
|---|---:|---:|
| CAPM | 3 | 12% |
| FF3 | **13** | **52%** |
| FF5 | 9 | 36% |

FF3 is the modal winner. FF5's 9 wins are selective: RMW/CMA improve pricing errors for some portfolios, but not systematically across the full portfolio set.

### Overall Scoreboard

| Metric | CAPM | FF3 | FF5 |
|---|---:|---:|---:|
| Mean absolute α | 0.198% | **0.087%** | **0.087%** |
| Mean $R^2$ | 73.42% | 91.00% | **91.64%** |
| Mean adjusted $R^2$ | 73.42% | 91.00% | **91.62%** |
| Mean residual volatility | 2.94% | 1.66% | **1.60%** |
| Raw significant α | 7 | 6 | 6 |
| BH-significant α | — | 3 | 4 |
| GRS statistic | 4.170 | 3.610 | **3.227** |
| Portfolios won by absolute α | 3 | **13** | 9 |

---

## Final Conclusion

- **CAPM is dominated by FF3.** This is the largest single improvement in the study, occurring across explanatory power, pricing error, and residual risk.
- **FF3 captures almost all of the value beyond CAPM.** FF3 → FF5 adds only **+0.64 percentage points** of mean $R^2$ and reduces mean residual volatility by only **0.06 percentage points**. Mean absolute α is unchanged.
- **FF5 is selective, not broadly superior.** It delivers the highest $R^2$, lowest residual volatility, and lowest GRS statistic, but it does *not* reduce mean absolute α relative to FF3 and adds one BH-significant portfolio rather than removing any.
- **No model passes GRS.** CAPM, FF3, and FF5 all reject the joint zero-alpha restriction. Significant joint pricing errors persist even at five factors.

**Bottom line:** **FF3** is the pragmatic, parsimonious choice for this portfolio set. **FF5** is a reasonable expanded benchmark, but its marginal value here is small and concentrated rather than general.
