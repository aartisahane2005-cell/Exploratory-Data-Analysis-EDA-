# Task 5: Exploratory Data Analysis (EDA) — Titanic Dataset

## Objective
Extract statistical and visual insights from the **Titanic Passenger Manifest** (`n = 891` passengers, `12` columns) using Python (`pandas`, `numpy`, `matplotlib`, `seaborn`) to identify survival patterns, feature relationships, skewness, multicollinearity, and data anomalies.

## Deliverables
- **Executed Jupyter Notebook (`.ipynb`):** [`notebooks/Titanic_EDA.ipynb`](notebooks/Titanic_EDA.ipynb)
- **PDF Report of Findings:** [`reports/Titanic_EDA_Report.pdf`](reports/Titanic_EDA_Report.pdf)
- **High-DPI Visualizations (8 figures):** [`reports/figures/`](reports/figures/)
- **Interview Questions & Answers:** [`INTERVIEW_QUESTIONS.md`](INTERVIEW_QUESTIONS.md)

![Titanic Correlation Heatmap & VIF Audit](reports/figures/06_correlation_heatmap_and_vif.png)

## Mini-Guide Coverage
- **a. Structural Profiling (`.info()`, `.describe()`, `.value_counts()`):** Audited 891 rows × 12 columns, 0 duplicate rows, missingness across `Cabin` (`687`, `77.1%`), `Age` (`177`, `19.87%`), and `Embarked` (`2`, `0.22%`), plus skewness and zero-fare records (`15`).
- **b. `sns.heatmap()` & `sns.pairplot()`:** Annotated Pearson correlation heatmap, Variance Inflation Factor (VIF) multicollinearity check across base numeric features, and 5-feature survival pairplot.
- **c. Relationships & Trends:** Quantified survival gradients across `Sex`, `Pclass`, `Embarked`, `HasCabin`, `Title`, `AgeGroup`, `FamilyGroup`, and `Pclass × Sex`.
- **d. Histograms, Boxplots & Scatterplots:** Built `Age` and `Fare` histograms + KDEs, IQR boxplots, grouped class/survival boxplots, and raw vs. `log1p(Fare)` scatterplots.
- **e. Visual Observations:** Written analytical observations directly below every figure in both [`notebooks/Titanic_EDA.ipynb`](notebooks/Titanic_EDA.ipynb) and [`reports/Titanic_EDA_Report.pdf`](reports/Titanic_EDA_Report.pdf).
- **f. Summary of Findings:** Executive takeaways, data quality anomalies, and feature engineering / imputation recommendations.

## Key Findings
1. **Overall Survival & Class Imbalance:** `342` of `891` passengers survived (**`38.38%`**) while `549` perished (`61.62%`).
2. **Strongest Survival Predictors (`Sex` & `Pclass`):**
   - Females survived at **`74.2%`** (`233/314`) vs. **`18.89%`** (`109/577`) for males.
   - 1st Class survived at **`62.96%`**, 2nd Class at **`47.28%`**, and 3rd Class at **`24.24%`**.
   - At the intersection (`Pclass × Sex`), 1st-class females reached **`96.81%`** survival compared to **`13.54%`** for 3rd-class males.
3. **Informative Missingness (`HasCabin`):** Passengers with a recorded `Cabin` survived at **`66.67%`** vs. **`29.99%`** for those missing a `Cabin` record.
4. **Non-Linear Family Size Effect & Age Priority:** Small families (`2–4` members) achieved **`57.88%`** survival vs. **`30.35%`** for solo travelers and **`16.13%`** for large families (`5+`). Children (`0–12` years) survived at **`57.97%`** vs. **`22.73%`** for seniors (`60+`).
5. **Skewness, Outliers & Multicollinearity:**
   - `Fare` is strongly right-skewed (`skew = 4.787`, median `£14.45`, max `£512.33`, `116` IQR outliers = `13.02%`, and `15` zero-fare anomalies); `np.log1p(Fare)` reduces skewness to **`0.395`**.
   - Base numeric predictors (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`) all show **VIF < 2.0** (max `1.707`), indicating low multicollinearity.

## Project Structure
```text
task5-eda/
├── data/
│   ├── raw/titanic.csv                       # 891-row Titanic dataset
│   └── processed/
│       ├── titanic_eda_enriched.csv          # Enriched dataset with EDA features
│       └── eda_summary_metrics.json          # Verified summary & breakdown metrics
├── notebooks/
│   └── Titanic_EDA.ipynb                     # Executed Jupyter Notebook with inline visuals
├── reports/
│   ├── Titanic_EDA_Report.pdf                # Multi-page PDF report of findings
│   └── figures/                              # 8 high-DPI PNG charts (01–08)
├── src/
│   ├── prepare_data.py                       # Dataset loader & statistical profiler
│   ├── build_notebook.py                     # Notebook generator & nbconvert executor
│   └── generate_pdf_report.py                # ReportLab PDF report builder
├── tests/
│   └── test_eda_project.py                   # Automated pytest verification suite
├── INTERVIEW_QUESTIONS.md                    # Answers to all 7 interview questions
├── requirements.txt
└── README.md
```

## How to Reproduce
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Prepare data, execute notebook, and build PDF report
python src/prepare_data.py
python src/build_notebook.py
python src/generate_pdf_report.py

# 4. Run automated verification tests
pytest -v
```
