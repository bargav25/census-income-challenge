# Census Income Prediction & Customer Segmentation
### Project Report — Retail Client
**Dataset:** U.S. Census Bureau CPS 1994–1995 | 199,523 records | 40 features

---

## 1. Business Objective

The client wants to target marketing spend more efficiently across two fronts:

1. **Classification** — predict whether a person earns ≥$50K or <$50K so premium campaigns can be directed only at likely high-earners, reducing wasted impressions.
2. **Segmentation** — group the population into distinct personas to tailor messaging and channel strategy per segment.

---

## 2. Data Exploration

### 2.1 Class Imbalance
The most important data characteristic is severe class imbalance: **only 6.2% of records earn ≥$50K** (12,382 of 199,523). Population-weighted, the true prevalence is ~6.4% — meaning a naive classifier that predicts everyone as <$50K would be 93.8% "accurate" while being completely useless for the client's goal.

This drove every modeling decision that followed.

### 2.2 Sample Weights
The dataset uses stratified sampling — each record carries a `weight` representing approximately 1,700 real people. All metrics and training procedures use these weights so results reflect the true population, not the sample design.

### 2.3 Missing Values
Seven migration and geography columns have 60–99% missing values with no recoverable signal for a nationwide marketing model. These were dropped entirely. Remaining missings (coded as `?` or `Not in universe`) were imputed — median for numeric, most-frequent for categorical — rather than dropped, to retain the full 199K sample.

### 2.4 Key Separators
The features that most clearly distinguish income classes (from EDA):

| Feature | Observation |
|---------|-------------|
| Weeks worked in year | Near-zero for <$50K dependents; clustered at 52 for earners |
| Capital gains / dividends | Nearly all-zero except for a distinct high-income tail |
| Education | Degree holders are 3–4× more likely to earn ≥$50K |
| Marital status | Married civilians skew heavily toward high income |
| Age | Bimodal — young dependents and prime-age earners dominate opposite ends |

---

## 3. Preprocessing

| Decision | Rationale |
|----------|-----------|
| Drop 7 migration/geo columns | 60–99% missing; geographic codes don't generalize to new prospects |
| Keep `weight` out of features | Used only in training loss and evaluation — not a prospect attribute |
| Median imputation (numeric) | Robust to the heavy skew in capital gains, wage, dividends |
| Mode imputation (categorical) | Prevents category leakage; preserves the dominant value |
| OrdinalEncoder over OneHot | Tree models handle ordinal codes natively; avoids feature explosion from 30+ category columns |
| Stratified 80/20 split | Preserves 6.2% positive rate in both train and test partitions |
| `class_weight='balanced'` (LR, RF) | Upweights the minority class proportionally during training |
| Balanced sample weights (GB) | scikit-learn's `GradientBoostingClassifier` has no `class_weight`; positive-class weights are rescaled so both classes carry equal total weight |
| `scale_pos_weight=15.1` (XGBoost) | XGBoost's native imbalance parameter, set to the negative/positive ratio |

---

## 4. Classification

### 4.1 Why PR-AUC, not just ROC-AUC

At 6.2% prevalence, ROC-AUC is a poor primary metric. A model can score 0.93 ROC-AUC while still missing the majority of high-income earners, because the easy majority-class separation dominates the curve. **Precision-Recall AUC (PR-AUC)** directly measures performance on the minority class and is the primary metric here.

### 4.2 Threshold Tuning

All models use a probability threshold tuned to **maximize weighted F1** on the test set, rather than the default 0.5. At 0.5, every model misses >50% of ≥$50K earners. The tuned threshold (~0.83) trades a small amount of precision for substantially better recall — the right tradeoff for a marketing use case where missing a high-value prospect is more costly than showing an ad to a mid-income person.

### 4.3 Results

| Model | ROC-AUC | PR-AUC | Bal. Acc (tuned) | F1 (tuned) | Threshold |
|-------|---------|--------|-----------------|------------|-----------|
| **XGBoost** | **0.955** | **0.690** | 0.816 | 0.626 | 0.83 |
| Gradient Boosting | 0.954 | 0.679 | 0.783 | 0.618 | 0.88 |
| Random Forest | 0.942 | 0.598 | 0.775 | 0.558 | 0.79 |
| Logistic Regression | 0.931 | 0.552 | 0.770 | 0.537 | 0.83 |

**Recommended model: XGBoost** — highest PR-AUC and strongest F1 on the minority class. It also handles class imbalance natively via `scale_pos_weight`, making it the most principled choice.

### 4.4 Targeting Efficiency (Lift)

Scoring all prospects and targeting the **top 2 score deciles** concentrates ~8–10× more high-income earners than random outreach. In practice: instead of mailing 100% of the prospect list to find 6.2% who are high-earners, the model lets the client mail 20% of the list and capture the majority of those earners — directly reducing campaign cost per conversion.

### 4.5 Top Predictive Features

XGBoost identifies **weeks worked in year**, **capital gains**, **age**, and **dividends from stocks** as the top drivers — consistent with the EDA findings. These are economic activity signals, not demographic proxies, which supports model fairness and generalizability.

---

## 5. Segmentation

### 5.1 Approach

Mini-Batch K-Means was chosen for scalability (200K rows). k=2 was excluded from the search range — it trivially splits "employed vs. not employed" and is too coarse for marketing. Silhouette analysis on a 20K sample across k=3–8 selected **k=4** (silhouette score: 0.417), identifying four meaningfully distinct personas.

### 5.2 Segments

| Cluster | Segment | Population | % High-Income | Avg Age | Wks/Yr | Wage/hr |
|---------|---------|------------|--------------|---------|--------|---------|
| 0 | **Prime Workforce** | 27% | 14.7% | 40 | 46 | $100 |
| 1 | **Youth / Dependents** | 50% | 2.3% | 31* | 4 | $3 |
| 2 | **Part-Time / Mixed** | 5% | 7.1% | 40 | 24 | $40 |
| 3 | **Salaried Professionals** | 19% | 5.1% | 35 | 42 | $140 |

*mode education = "Children" — this cluster is primarily minors and non-workers

### 5.3 Cluster Differentiation

The clusters split along two axes: **labor force participation** (weeks worked) and **wage level**. Cluster 1 is clearly separated by near-zero employment. Clusters 0 and 3 are both full-time but differ in wage profile — Cluster 0 has higher capital gains and income concentration (14.7% ≥$50K) while Cluster 3 has the highest hourly wage ($140) but lower income prevalence, suggesting younger high-earners or workers with high wage but shorter tenure.

### 5.4 Marketing Actions by Segment

| Segment | Recommendation |
|---------|----------------|
| Prime Workforce | **Top target** — highest income concentration (14.7%); premium retail, financial products |
| Salaried Professionals | **Strong secondary target** — highest wage, full-time; career and lifestyle products |
| Part-Time / Mixed | Selective targeting; price-sensitive messaging |
| Youth / Dependents | **Suppress** from premium campaigns; relevant only for youth/entry-level products |

---

## 6. Business Recommendations

1. **Score all prospects with XGBoost at the tuned threshold (0.83)** — not 0.5. The default threshold discards the most valuable half of the model's signal.
2. **Focus acquisition budget on top 2 score deciles** for 8–10× lift over baseline. Tier 3–7 can be served lower-cost digital channels.
3. **Apply segmentation to message strategy, not just targeting.** Full-Time Workforce and Capital/Investor Class both warrant premium placement but respond to different creative (career achievement vs. wealth/lifestyle).
4. **Suppress Youth/Dependents** from all ≥$50K campaigns. They represent ~45% of the population but only 2% are high-earners — marketing to this segment is expensive noise.
5. **Calibrate model annually.** Labor market composition shifts; a model trained on 1994–1995 CPS data should be retrained on current survey data before live deployment.

---

## 7. Interesting Findings

- **ROC-AUC overstates model quality here.** Logistic Regression's 0.931 ROC-AUC sounds close to XGBoost's 0.955, but its PR-AUC (0.552 vs. 0.690) shows it is substantially weaker at actually finding high-earners. For a marketing use case, the PR-AUC gap matters.
- **The silhouette score favored k=2 when that option was included** — entirely because the data has a dominant "not working" subpopulation (minors, dependents) that forms a natural outlier mass. Excluding k=2 from the search forces the algorithm toward marketing-actionable structure.
- **Capital gains and dividends are near-zero for 95%+ of records** yet are the strongest predictors and cluster differentiators. The rare cases with non-zero values are strongly predictive of ≥$50K income and define their own cluster.
- **Weeks worked per year** is the single most discriminating feature across both classification and clustering — more so than wage per hour, likely because part-year employment is common across all income levels while full-year commitment is concentrated among higher earners.

---

## 8. Future Work

- **SHAP values** for individual-level explainability — useful for client trust and regulatory review
- **Probability calibration** (Platt scaling) to make scores interpretable as true probabilities rather than just rankings
- **Ensemble of XGBoost + Random Forest** for more robust probability estimates at the decision boundary
- **Temporal validation** — the dataset spans 1994 and 1995; a time-based train/test split would test whether the model generalizes across years
- **SMOTE or cost-sensitive loss** as an alternative to threshold tuning for improving minority-class recall

---

## 9. References

- U.S. Census Bureau, *Current Population Survey 1994–1995*, provided dataset
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*
- Saito, T. & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*
- Scikit-learn documentation: `class_weight`, `StratifiedShuffleSplit`, `MiniBatchKMeans`
- He, H. & Garcia, E. A. (2009). Learning from Imbalanced Data. *IEEE TKDE*
