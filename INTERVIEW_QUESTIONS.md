# Task 5: Exploratory Data Analysis (EDA) — Interview Questions & Answers

## 1. What is EDA and why is it important?
**Exploratory Data Analysis (EDA)** is the systematic process of investigating a dataset using summary statistics and visualizations to understand its structure, distributions, relationships, patterns, trends, and anomalies before formal modeling or hypothesis testing.

**Why it is important:**
- **Data quality & cleaning:** Identifies missing values, duplicates, incorrect data types, and impossible/anomalous entries early (e.g., missing `Age` and `Cabin` values or zero `Fare` records in the Titanic dataset).
- **Assumption checking:** Reveals skewness, outliers, class imbalance, and non-linear relationships that guide feature transformations and model selection.
- **Feature engineering:** Uncovers domain signals (such as family size from `SibSp + Parch + 1`, or passenger title extracted from `Name`) that improve downstream predictive performance.
- **Stakeholder alignment:** Translates raw rows into clear, defensible business or analytical narratives before committing to expensive modeling.

---

## 2. Which plots do you use to check correlation?
- **Correlation Heatmap (`sns.heatmap`):** Displays Pearson, Spearman, or Kendall correlation coefficients across all numeric feature pairs using a diverging color scale, making strong positive/negative linear (or monotonic) relationships immediately visible.
- **Scatter Plot (`sns.scatterplot` / `plt.scatter`):** Examines the exact shape (linear, curved, clustered, heteroscedastic) and outliers between two continuous variables, optionally colored (`hue`) by a categorical target.
- **Pair Plot (`sns.pairplot`):** Combines pairwise scatter plots across multiple numeric features with diagonal univariate distributions (`hist`/`kde`), helping spot linear and non-linear trends at a glance.
- **Regression Plot (`sns.regplot` / `sns.lmplot`) & Joint Plot (`sns.jointplot`):** Overlays a fitted trend line (or LOWESS curve) and marginal distributions to quantify direction, slope, and spread.

---

## 3. How do you handle skewed data?
First, measure skewness (e.g., `df[col].skew()`, histograms, and Q-Q plots) and verify whether skewness reflects genuine domain structure (such as ticket `Fare` or income) or data errors.

**Common techniques:**
1. **Mathematical transformations (for right-skewed positive data):**
   - **Log transform (`np.log1p(x)`):** Compresses large right tails (ideal for `Fare` where zeros exist).
   - **Square-root (`np.sqrt(x)`) or Box-Cox / Yeo-Johnson (`PowerTransformer`):** Stabilizes variance and moves distributions closer to normality (Yeo-Johnson also supports zero and negative values).
2. **Robust statistics & scaling:** Use **median** and **IQR** instead of mean/standard deviation, or scale with `RobustScaler` instead of `StandardScaler`.
3. **Binning / Discretization:** Group skewed continuous features into quantile or domain bins (e.g., fare quartiles or age groups).
4. **Capping / Winsorizing (when extreme outliers distort linear models):** Clip extreme percentiles (e.g., 1st/99th) only when justified and documented.
5. **Tree-based models:** Algorithms like Random Forest, XGBoost, and LightGBM are invariant to monotonic feature transformations and naturally handle skewed predictors.

---

## 4. How to detect multicollinearity?
Multicollinearity occurs when two or more predictor variables are highly linearly correlated, inflating coefficient variance and destabilizing regression interpretation.

**Detection methods:**
1. **Correlation Matrix & Heatmap:** Pairwise Pearson correlation $|r| > 0.7$–$0.8$ indicates strong bivariate collinearity (e.g., `Pclass` vs. `Fare`, or `FamilySize` vs. `SibSp`/`Parch`). Note that pairwise checks miss *multi-feature* linear dependencies ($X_1 \approx a X_2 + b X_3$).
2. **Variance Inflation Factor (VIF):** Measures how much a feature's variance is inflated by linear regression against all other predictors:
   $$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
   - $\text{VIF} = 1$: No correlation
   - $1 < \text{VIF} < 5$: Moderate / generally acceptable
   - $\text{VIF} \ge 5$ (or $\ge 10$): High multicollinearity warranting feature removal, combination, or regularization (Ridge/Lasso/PCA).
3. **Condition Number / Eigenvalues of $X^TX$:** A condition number $> 30$ signals severe multicollinearity across the design matrix.

---

## 5. What are univariate, bivariate, and multivariate analyses?
| Analysis Type | Variables Examined | Typical Statistics & Visuals | Example on Titanic |
| :--- | :--- | :--- | :--- |
| **Univariate** | **1 variable** at a time | `.describe()`, `.value_counts()`, skewness, histograms, KDEs, boxplots, countplots | Distribution of `Age`, skewness of `Fare`, overall `Survived` rate |
| **Bivariate** | **2 variables** (feature vs. target or feature vs. feature) | Cross-tabulations, grouped means, Pearson/Spearman $r$, scatter plots, box/violin plots by category, grouped bar charts | `Sex` vs. `Survived`, `Pclass` vs. `Survived`, `Age` vs. `Fare` |
| **Multivariate** | **3 or more variables** simultaneously | Pairplots with `hue`, correlation heatmaps, faceted grids (`catplot`/`FacetGrid`), clustered heatmaps, pivot tables | `Survived` rate across `Pclass` × `Sex` × `Age` or `Embarked` × `Pclass` × `Fare` |

---

## 6. Difference between heatmap and pairplot?
| Dimension | `sns.heatmap()` | `sns.pairplot()` |
| :--- | :--- | :--- |
| **What it shows** | A **2D color-coded matrix** of summary values (commonly correlation coefficients or pivot/crosstab counts) | A **grid of raw data plots**: scatter plots on off-diagonals and histograms/KDEs on the diagonal |
| **Granularity** | **Aggregated** (1 number per variable pair) | **Observation-level** (every individual row plotted) |
| **Strengths** | Scales cleanly to many variables; makes exact numerical magnitudes easy to read via annotations (`annot=True`) | Detects **non-linear** patterns, clusters, bimodal distributions, and individual **outliers** that correlation numbers hide |
| **Limitations** | Linear correlation (Pearson) misses curved relationships and can be misled by outliers (e.g., Anscombe's quartet) | Becomes cluttered and slow when there are too many columns (> 6–8) or huge row counts |

---

## 7. How do you summarize your insights?
An effective EDA summary moves from **data health** to **quantified findings** to **actionable next steps**:
1. **Executive Overview (TL;DR):** State dataset scope (rows, columns, missingness) and the 3–5 headline findings upfront.
2. **Quantify Every Claim:** Anchor observations with concrete numbers (percentages, medians, IQRs, correlations, sample sizes) rather than vague phrases like "many" or "strongly correlated."
3. **Structure by Analytical Flow:** Progress logically from *Data Quality & Anomalies* → *Univariate Distributions* → *Bivariate Drivers of the Target* → *Multivariate Interactions*.
4. **Pair Visuals with Captions ("What" + "So What"):** Under each chart, explicitly state the observed pattern, any anomalies/caveats, and why it matters.
5. **Acknowledge Limitations & Next Steps:** Note missing-data biases (e.g., `Cabin` missingness correlating with `Pclass`), outliers, and concrete recommendations for feature engineering, imputation, or modeling.
