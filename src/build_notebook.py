"""Build and execute the Titanic EDA Jupyter Notebook (notebooks/Titanic_EDA.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT_DIR / "data" / "processed" / "eda_summary_metrics.json"
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "Titanic_EDA.ipynb"


def _rate(rows: list[dict], key: str) -> dict:
    for r in rows:
        if r["group"] == key:
            return r
    raise KeyError(f"Group {key!r} not found")


def _pclass_sex_rate(rows: list[dict], pclass: int, sex: str) -> float:
    for r in rows:
        if r["pclass"] == pclass and r["sex"] == sex:
            return r["survival_rate_pct"]
    raise KeyError(f"Pair ({pclass}, {sex}) not found")


def create_notebook(metrics: dict) -> nbf.NotebookNode:
    """Create the structured EDA notebook with verified metric observations."""
    nb = nbf.v4.new_notebook()
    cells = []

    sex_f = _rate(metrics["survival_by_sex"], "female")
    sex_m = _rate(metrics["survival_by_sex"], "male")
    pc1 = _rate(metrics["survival_by_pclass"], "1")
    pc2 = _rate(metrics["survival_by_pclass"], "2")
    pc3 = _rate(metrics["survival_by_pclass"], "3")
    emb_c = _rate(metrics["survival_by_embarked"], "C")
    emb_q = _rate(metrics["survival_by_embarked"], "Q")
    emb_s = _rate(metrics["survival_by_embarked"], "S")
    cab_yes = _rate(metrics["survival_by_has_cabin"], "1")
    cab_no = _rate(metrics["survival_by_has_cabin"], "0")
    fam_solo = _rate(metrics["survival_by_family_group"], "Solo (1)")
    fam_small = _rate(metrics["survival_by_family_group"], "Small (2-4)")
    fam_large = _rate(metrics["survival_by_family_group"], "Large (5+)")
    child = _rate(metrics["survival_by_age_group"], "Child (0-12)")
    senior = _rate(metrics["survival_by_age_group"], "Senior (60+)")

    c1_f = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 1, "female")
    c2_f = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 2, "female")
    c3_f = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 3, "female")
    c1_m = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 1, "male")
    c2_m = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 2, "male")
    c3_m = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 3, "male")

    age_out = metrics["age_outliers"]
    fare_out = metrics["fare_outliers"]
    miss = metrics["missing_values"]
    corr = metrics["correlation_pearson"]

    cells.append(
        nbf.v4.new_markdown_cell(
            "# Task 5: Exploratory Data Analysis (EDA) — Titanic Dataset\n\n"
            "**Objective:** Extract statistical and visual insights from passenger demographics, "
            "ticket classes, fares, family structures, and survival outcomes.\n\n"
            "**Tools:** Python (`pandas`, `numpy`, `matplotlib`, `seaborn`)\n\n"
            "### Mini-Guide Coverage Checklist\n"
            "- **a.** `.info()`, `.describe()`, `.value_counts()`, missingness & skewness audit\n"
            "- **b.** `sns.heatmap()` (correlation + VIF) & `sns.pairplot()`\n"
            "- **c.** Relationships & trends across demographics, class, fare, embarkation, and family size\n"
            "- **d.** Histograms, boxplots, and scatterplots\n"
            "- **e.** Written observations directly below each visual\n"
            "- **f.** Executive summary of findings, anomalies, and modeling recommendations"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n\n"
            "# Resolve project paths reliably whether executed from notebooks/ or repo root\n"
            "CWD = Path.cwd()\n"
            "ROOT = CWD.parent if CWD.name == 'notebooks' else CWD\n"
            "RAW_CSV = ROOT / 'data' / 'raw' / 'titanic.csv'\n"
            "ENRICHED_CSV = ROOT / 'data' / 'processed' / 'titanic_eda_enriched.csv'\n"
            "FIG_DIR = ROOT / 'reports' / 'figures'\n"
            "FIG_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "# Consistent analytical theme\n"
            "PALETTE_SURV = {0: '#D9534F', 1: '#0D9488'}\n"
            "PALETTE_SURV_LABEL = {'Perished': '#D9534F', 'Survived': '#0D9488'}\n"
            "NAVY = '#1E3A5F'\n"
            "SLATE = '#475569'\n"
            "AMBER = '#D97706'\n\n"
            "sns.set_theme(style='whitegrid', context='notebook')\n"
            "plt.rcParams.update({\n"
            "    'figure.dpi': 120,\n"
            "    'savefig.dpi': 200,\n"
            "    'axes.titleweight': 'bold',\n"
            "    'axes.titlesize': 12,\n"
            "    'axes.labelsize': 10,\n"
            "})\n\n"
            "df = pd.read_csv(RAW_CSV)\n"
            "df_eda = pd.read_csv(ENRICHED_CSV)\n"
            "print(f'Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns | Duplicate rows: {df.duplicated().sum()}')\n"
            "df.head()"
        )
    )

    # Section 2: Structural profiling
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Structural Profiling: `.info()`, `.describe()`, and `.value_counts()`"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "print('=== DATAFRAME INFO ===')\n"
            "df.info()\n\n"
            "print('\\n=== MISSING VALUES AUDIT ===')\n"
            "missing_df = pd.DataFrame({\n"
            "    'Missing_Count': df.isna().sum(),\n"
            "    'Missing_Pct': (df.isna().mean() * 100).round(2),\n"
            "    'Dtype': df.dtypes\n"
            "})\n"
            "display(missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False))"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "print('=== NUMERIC SUMMARY (.describe()) ===')\n"
            "num_desc = df.describe().T\n"
            "num_desc['skewness'] = df[num_desc.index].skew().round(3)\n"
            "display(num_desc.round(3))\n\n"
            "print('\\n=== CATEGORICAL SUMMARY (.describe(include=object)) ===')\n"
            "display(df.describe(include=['object', 'str']).T)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "print('=== KEY VALUE COUNTS (.value_counts()) ===')\n"
            "for col in ['Survived', 'Pclass', 'Sex', 'Embarked', 'SibSp', 'Parch']:\n"
            "    vc = df[col].value_counts(dropna=False)\n"
            "    pct = (df[col].value_counts(dropna=False, normalize=True) * 100).round(2)\n"
            "    summary = pd.DataFrame({'Count': vc, 'Pct (%)': pct})\n"
            "    print(f'\\n-- {col} --')\n"
            "    display(summary)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Structural Audit\n"
            f"- **Dataset Scale & Integrity:** `{metrics['shape']['rows']}` passenger records across `{metrics['shape']['columns']}` columns with **{metrics['duplicates']} exact duplicate rows**.\n"
            f"- **Target Class Balance:** Only **{metrics['overall_survived']} passengers ({metrics['overall_survival_rate_pct']}%) survived**, while **{metrics['overall_perished']} ({round(100 - metrics['overall_survival_rate_pct'], 2)}%) perished** — a moderate ~38/62 class imbalance.\n"
            f"- **Missing Data:** `Cabin` is missing in **{miss['Cabin']['count']} rows ({miss['Cabin']['pct']}%)** (predominantly 2nd/3rd class), `Age` is missing in **{miss['Age']['count']} rows ({miss['Age']['pct']}%)**, and `Embarked` has only **{miss['Embarked']['count']} missing values ({miss['Embarked']['pct']}%)**.\n"
            f"- **Skewness & Anomalies:** `Fare` is strongly right-skewed (**skew = {metrics['skewness']['Fare']}**) with a mean of £32.20 vs. median of £{fare_out['median']:.2f}, max £{fare_out['max']:.2f}, and **{metrics['fare_zero_count']} zero-fare records** (crew/complimentary tickets)."
        )
    )

    # Section 3: Univariate
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Univariate Analysis: Histograms & Boxplots"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(2, 2, figsize=(13, 9))\n\n"
            "# 1) Age Histogram + KDE\n"
            "sns.histplot(df['Age'].dropna(), bins=30, kde=True, color=NAVY, alpha=0.75, ax=axes[0, 0])\n"
            "axes[0, 0].axvline(df['Age'].mean(), color=AMBER, linestyle='--', linewidth=2, label=f\"Mean: {df['Age'].mean():.1f}\")\n"
            "axes[0, 0].axvline(df['Age'].median(), color='#0D9488', linestyle='-', linewidth=2, label=f\"Median: {df['Age'].median():.1f}\")\n"
            "axes[0, 0].set_title('Age Distribution (Histogram + KDE)')\n"
            "axes[0, 0].set_xlabel('Age (Years)')\n"
            "axes[0, 0].legend()\n\n"
            "# 2) Fare Histogram + KDE (Raw vs Log1p inset effect via twin / comparison)\n"
            "sns.histplot(df['Fare'], bins=35, kde=True, color='#2563EB', alpha=0.75, ax=axes[0, 1])\n"
            "axes[0, 1].axvline(df['Fare'].mean(), color=AMBER, linestyle='--', linewidth=2, label=f\"Mean: £{df['Fare'].mean():.2f}\")\n"
            "axes[0, 1].axvline(df['Fare'].median(), color='#0D9488', linestyle='-', linewidth=2, label=f\"Median: £{df['Fare'].median():.2f}\")\n"
            "axes[0, 1].set_title(f\"Fare Distribution (Right-Skewed, Skew = {df['Fare'].skew():.2f})\")\n"
            "axes[0, 1].set_xlabel('Fare (£)')\n"
            "axes[0, 1].legend()\n\n"
            "# 3) Age Boxplot\n"
            "sns.boxplot(x=df['Age'].dropna(), color='#60A5FA', width=0.45, ax=axes[1, 0])\n"
            "axes[1, 0].set_title('Age Boxplot (IQR & Upper-Tail Outliers)')\n"
            "axes[1, 0].set_xlabel('Age (Years)')\n\n"
            "# 4) Fare Boxplot + Log1p Fare Histogram comparison\n"
            "sns.boxplot(x=df['Fare'], color='#93C5FD', width=0.45, ax=axes[1, 1])\n"
            "axes[1, 1].set_title('Fare Boxplot (Extreme Right-Tail Outliers)')\n"
            "axes[1, 1].set_xlabel('Fare (£)')\n\n"
            "fig.suptitle('Figure 1: Univariate Distributions & Outlier Audit (Age & Fare)', fontsize=14, fontweight='bold', y=1.01)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '01_univariate_distributions.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 1 (Age & Fare Histograms & Boxplots)\n"
            f"- **Age Distribution:** Roughly unimodal with a mild right skew (**skew = {metrics['skewness']['Age']}**), peaking among young adults (20–35 years). Median is **{age_out['median']} years** (IQR: {age_out['q1']}–{age_out['q3']}), with a visible infant/child bump under age 10 and **{age_out['outlier_count']} upper-tail outliers ({age_out['outlier_pct']}%)** above {age_out['upper_fence']} years (max {age_out['max']}).\n"
            f"- **Fare Skewness & Outliers:** `Fare` is severely right-skewed (**skew = {metrics['skewness']['Fare']}**). Half of all passengers paid **≤ £{fare_out['median']:.2f}** (IQR: £{fare_out['q1']:.2f}–£{fare_out['q3']:.2f}), yet **{fare_out['outlier_count']} fares ({fare_out['outlier_pct']}%)** exceed the upper IQR fence (£{fare_out['upper_fence']:.2f}), stretching up to **£{fare_out['max']:.2f}**.\n"
            f"- **Preprocessing Insight:** Applying `np.log1p(Fare)` reduces `Fare` skewness dramatically from **{metrics['skewness']['Fare']}** to **{metrics['fare_log1p_skew']}**, making linear/distance-based models much better behaved."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))\n"
            "cat_specs = [\n"
            "    ('SurvivedLabel', 'Survival Outcome', {'Perished': '#D9534F', 'Survived': '#0D9488'}),\n"
            "    ('PclassLabel', 'Passenger Class', {'1st Class': '#1E3A5F', '2nd Class': '#3B82F6', '3rd Class': '#94A3B8'}),\n"
            "    ('Sex', 'Passenger Sex', {'male': '#334155', 'female': '#EC4899'}),\n"
            "    ('Embarked', 'Embarkation Port', {'S': '#475569', 'C': '#0D9488', 'Q': '#D97706'}),\n"
            "]\n"
            "for ax, (col, title, pal) in zip(axes, cat_specs):\n"
            "    order = df_eda[col].dropna().value_counts().index\n"
            "    sns.countplot(data=df_eda, x=col, hue=col, order=order, hue_order=order, palette=pal, legend=False, ax=ax)\n"
            "    ax.set_title(title)\n"
            "    ax.set_xlabel('')\n"
            "    ax.set_ylabel('Passengers')\n"
            "    total = len(df_eda[col].dropna())\n"
            "    for p in ax.patches:\n"
            "        h = p.get_height()\n"
            "        ax.annotate(f'{int(h)}\\n({h/total*100:.1f}%)', (p.get_x() + p.get_width()/2, h),\n"
            "                    ha='center', va='bottom', fontsize=8.5, fontweight='bold')\n"
            "    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)\n\n"
            "fig.suptitle('Figure 2: Categorical Feature Distributions', fontsize=14, fontweight='bold', y=1.03)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '02_categorical_distributions.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 2 (Categorical Distributions)\n"
            f"- **Class Composition:** Over half of passengers traveled in **3rd Class ({pc3['passengers']} passengers, {round(pc3['passengers']/891*100, 1)}%)**, compared to **1st Class ({pc1['passengers']}, {round(pc1['passengers']/891*100, 1)}%)** and **2nd Class ({pc2['passengers']}, {round(pc2['passengers']/891*100, 1)}%)**.\n"
            f"- **Gender Skew:** Males comprised **64.8% ({sex_m['passengers']})** of passengers vs. **35.2% ({sex_f['passengers']})** females.\n"
            f"- **Embarkation Concentration:** Southampton (`S`) accounted for **{emb_s['passengers']} passengers (72.4% of non-missing)**, followed by Cherbourg (`C`, **{emb_c['passengers']}**) and Queenstown (`Q`, **{emb_q['passengers']}**)."
        )
    )

    # Section 4: Bivariate
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Bivariate Analysis: Survival Drivers, Boxplots & Scatterplots"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(2, 2, figsize=(13, 9))\n\n"
            "def plot_survival_rate(ax, col, title, labels_map=None, order=None):\n"
            "    tmp = df_eda.copy()\n"
            "    if labels_map:\n"
            "        tmp[col] = tmp[col].map(labels_map).fillna(tmp[col])\n"
            "    grp = tmp.groupby(col, dropna=True).agg(rate=('Survived', 'mean'), n=('Survived', 'count')).reset_index()\n"
            "    if order:\n"
            "        grp[col] = pd.Categorical(grp[col], categories=order, ordered=True)\n"
            "        grp = grp.sort_values(col)\n"
            "    bars = ax.bar(grp[col].astype(str), grp['rate'] * 100, color=[NAVY, '#2563EB', '#0D9488'][:len(grp)], width=0.55)\n"
            "    ax.axhline(df['Survived'].mean() * 100, color=AMBER, linestyle='--', linewidth=1.5, label='Overall Avg (38.4%)')\n"
            "    ax.set_title(title)\n"
            "    ax.set_ylabel('Survival Rate (%)')\n"
            "    ax.set_ylim(0, 100)\n"
            "    ax.legend(loc='upper right', fontsize=8.5)\n"
            "    for bar, (_, row) in zip(bars, grp.iterrows()):\n"
            "        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,\n"
            "                f\"{row['rate']*100:.1f}%\\n(n={int(row['n'])})\", ha='center', va='bottom', fontsize=9, fontweight='bold',\n"
            "                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.2))\n\n"
            "plot_survival_rate(axes[0, 0], 'Sex', 'Survival Rate by Sex', order=['female', 'male'])\n"
            "plot_survival_rate(axes[0, 1], 'PclassLabel', 'Survival Rate by Passenger Class', order=['1st Class', '2nd Class', '3rd Class'])\n"
            "plot_survival_rate(axes[1, 0], 'Embarked', 'Survival Rate by Embarkation Port', order=['C', 'Q', 'S'])\n"
            "plot_survival_rate(axes[1, 1], 'HasCabin', 'Survival Rate by Recorded Cabin', labels_map={1: 'Cabin Recorded', 0: 'No Cabin Record'}, order=['Cabin Recorded', 'No Cabin Record'])\n\n"
            "fig.suptitle('Figure 3: Bivariate Categorical Survival Drivers', fontsize=14, fontweight='bold', y=1.01)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '03_survival_categorical_drivers.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 3 (Categorical Survival Drivers)\n"
            f"- **Sex ('Women and Children First'):** Females survived at **{sex_f['survival_rate_pct']}%** (`{sex_f['survived']}/{sex_f['passengers']}`), nearly **4x** the male survival rate of **{sex_m['survival_rate_pct']}%** (`{sex_m['survived']}/{sex_m['passengers']}`).\n"
            f"- **Socioeconomic Class Gradient:** Survival dropped sharply by class — **{pc1['survival_rate_pct']}%** in 1st Class, **{pc2['survival_rate_pct']}%** in 2nd Class, and just **{pc3['survival_rate_pct']}%** in 3rd Class.\n"
            f"- **Embarkation Port (`C` vs `S`/`Q`):** Cherbourg (`C`) passengers had the highest survival (**{emb_c['survival_rate_pct']}%** vs. **{emb_q['survival_rate_pct']}%** at `Q` and **{emb_s['survival_rate_pct']}%** at `S`), largely because Cherbourg had a much higher share of 1st-class travelers (median fare £{emb_c['median_fare']} vs. £{emb_s['median_fare']} at `S`).\n"
            f"- **Missingness as Signal (`HasCabin`):** Passengers with a recorded cabin survived at **{cab_yes['survival_rate_pct']}%** compared to **{cab_no['survival_rate_pct']}%** without a cabin record — missing `Cabin` is informative (MAR/MNAR), not random noise."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n\n"
            "# Left: Age boxplot across Pclass & Survived\n"
            "sns.boxplot(data=df_eda, x='PclassLabel', y='Age', hue='SurvivedLabel',\n"
            "            order=['1st Class', '2nd Class', '3rd Class'], palette=PALETTE_SURV_LABEL, ax=axes[0])\n"
            "axes[0].set_title('Age Distribution by Class & Survival')\n"
            "axes[0].set_xlabel('Passenger Class')\n"
            "axes[0].set_ylabel('Age (Years)')\n"
            "axes[0].legend(title='Outcome')\n\n"
            "# Right: Log-scaled Fare boxplot across Pclass & Survived\n"
            "sns.boxplot(data=df_eda, x='PclassLabel', y='FareLog1p', hue='SurvivedLabel',\n"
            "            order=['1st Class', '2nd Class', '3rd Class'], palette=PALETTE_SURV_LABEL, ax=axes[1])\n"
            "axes[1].set_title('Log(1 + Fare) Distribution by Class & Survival')\n"
            "axes[1].set_xlabel('Passenger Class')\n"
            "axes[1].set_ylabel('log(1 + Fare)')\n"
            "axes[1].legend(title='Outcome')\n\n"
            "fig.suptitle('Figure 4: Age & Log-Fare Boxplots by Class and Survival', fontsize=14, fontweight='bold', y=1.02)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '04_age_fare_by_survival_boxplots.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 4 (Boxplots of Age & Log-Fare by Class & Survival)\n"
            f"- **Age Stratification Across Classes:** 1st-class passengers were notably older (median ~37 years) than 2nd-class (~29) and 3rd-class (~24). Within every class, **survivors skew younger** than those who perished; children (0–12 years) achieved a **{child['survival_rate_pct']}%** survival rate vs. **{senior['survival_rate_pct']}%** for seniors (60+).\n"
            "- **Fare Separation Within Class:** Even within 1st and 3rd class, survivors paid a visibly higher median fare than non-survivors, reflecting better cabin locations closer to boat decks or family/group tickets."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))\n\n"
            "# Left: Age vs Fare Scatterplot (raw scale)\n"
            "sns.scatterplot(data=df_eda, x='Age', y='Fare', hue='SurvivedLabel', style='PclassLabel',\n"
            "                palette=PALETTE_SURV_LABEL, alpha=0.75, s=55, ax=axes[0])\n"
            "axes[0].set_title('Age vs. Fare (Raw Scale)')\n"
            "axes[0].set_xlabel('Age (Years)')\n"
            "axes[0].set_ylabel('Fare (£)')\n"
            "axes[0].annotate('£512.33 1st-Class\\nOutliers (All Survived)', xy=(35.5, 512.33), xytext=(44, 435),\n"
            "                 arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.2), fontsize=8.5, fontweight='bold', color=NAVY)\n"
            "axes[0].legend(fontsize=8, loc='upper right')\n\n"
            "# Right: Age vs log(1+Fare) Scatterplot for clearer dense-region structure\n"
            "sns.scatterplot(data=df_eda, x='Age', y='FareLog1p', hue='SurvivedLabel', style='PclassLabel',\n"
            "                palette=PALETTE_SURV_LABEL, alpha=0.75, s=55, ax=axes[1])\n"
            "axes[1].set_title('Age vs. log(1 + Fare) (Clearer Separation)')\n"
            "axes[1].set_xlabel('Age (Years)')\n"
            "axes[1].set_ylabel('log(1 + Fare)')\n"
            "axes[1].axhline(np.log1p(1), color=SLATE, linestyle=':', linewidth=1.2)\n"
            "axes[1].text(1, 0.35, '£0 Fare Anomalies (n=15)', fontsize=8.5, color=SLATE, fontweight='bold')\n"
            "axes[1].legend(fontsize=8, loc='lower right')\n\n"
            "fig.suptitle('Figure 5: Scatterplot Analysis — Age vs. Fare by Survival & Class', fontsize=14, fontweight='bold', y=1.02)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '05_age_vs_fare_scatterplot.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 5 (Age vs. Fare Scatterplots)\n"
            "- **High-Fare Survival Cluster:** All passengers paying the maximum **£512.33** fare survived, and survival density rises visibly above `log(1 + Fare) ≈ 3.5` (~£32+).\n"
            "- **Young Child Survival Band:** At the left edge (`Age < 10`), green survival markers dominate across 1st and 2nd class, confirming age-priority boarding.\n"
            f"- **Zero-Fare Anomaly:** **{metrics['fare_zero_count']} passengers** have `Fare = £0.00` (all adult males mostly in 1st–3rd class, nearly all of whom perished) — an important anomaly to flag during feature cleaning."
        )
    )

    # Section 5: Multivariate
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Multivariate Analysis: `sns.heatmap()`, `sns.pairplot()`, VIF & Interactions"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "num_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'HasCabin']\n"
            "corr_mat = df_eda[num_cols].corr(method='pearson')\n\n"
            "# Compute VIF for base numeric predictors via inverse correlation matrix\n"
            "vif_cols = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']\n"
            "vif_sub = df[vif_cols].dropna().astype(float)\n"
            "corr_inv = np.linalg.inv(vif_sub.corr().values)\n"
            "vif_df = pd.DataFrame({\n"
            "    'Feature': vif_cols,\n"
            "    'VIF': [float(corr_inv[i, i]) for i in range(len(vif_cols))]\n"
            "}).sort_values('VIF', ascending=True)\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={'width_ratios': [1.45, 1]})\n\n"
            "mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)\n"
            "sns.heatmap(corr_mat, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,\n"
            "            vmin=-1, vmax=1, linewidths=0.6, square=True, cbar_kws={'shrink': 0.8}, ax=axes[0])\n"
            "axes[0].set_title('Pearson Correlation Heatmap (Numeric Features)')\n\n"
            "bars = axes[1].barh(vif_df['Feature'], vif_df['VIF'], color=NAVY, height=0.52)\n"
            "axes[1].axvline(5.0, color='#D9534F', linestyle='--', linewidth=1.5, label='Concern Threshold (VIF = 5)')\n"
            "axes[1].set_title('Multicollinearity Check (VIF)')\n"
            "axes[1].set_xlabel('Variance Inflation Factor (VIF)')\n"
            "axes[1].set_xlim(0, 6)\n"
            "axes[1].legend(loc='lower right')\n"
            "for bar in bars:\n"
            "    w = bar.get_width()\n"
            "    axes[1].text(w + 0.12, bar.get_y() + bar.get_height()/2, f'{w:.2f}', va='center', fontweight='bold')\n\n"
            "fig.suptitle('Figure 6: Correlation Heatmap & Multicollinearity (VIF) Audit', fontsize=14, fontweight='bold', y=1.02)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '06_correlation_heatmap_and_vif.png', bbox_inches='tight')\n"
            "plt.show()\n"
            "display(vif_df.sort_values('VIF', ascending=False))"
        )
    )

    max_vif = max(metrics["vif"], key=lambda x: x["vif"])
    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 6 (Correlation Heatmap & VIF)\n"
            f"- **Strongest Linear Drivers of `Survived`:** `Pclass` shows the strongest negative numeric correlation (**r = {corr['Survived']['Pclass']}**), followed by `HasCabin` (+0.32) and `Fare` (**r = +{corr['Survived']['Fare']}**).\n"
            f"- **Feature Inter-Correlations:** `Pclass` and `Fare` are moderately negatively correlated (**r = {corr['Pclass']['Fare']}**) because higher classes cost more; `Age` and `Pclass` correlate negatively (**r = {corr['Pclass']['Age']}**) as 1st-class passengers were older. Meanwhile, `FamilySize` correlates heavily with `SibSp` (+0.89) and `Parch` (+0.78) by construction.\n"
            f"- **Multicollinearity Result (VIF):** Among the five raw numeric predictors (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`), all VIFs remain well below 5.0 (highest is **{max_vif['feature']} at VIF = {max_vif['vif']}**), meaning there is no severe multicollinearity unless derived `FamilySize` is included alongside both `SibSp` and `Parch`."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "pair_cols = ['Survived', 'Pclass', 'Age', 'FareLog1p', 'FamilySize']\n"
            "g = sns.pairplot(\n"
            "    df_eda[pair_cols].dropna(),\n"
            "    hue='Survived',\n"
            "    palette=PALETTE_SURV,\n"
            "    diag_kind='kde',\n"
            "    plot_kws={'alpha': 0.55, 's': 28, 'edgecolor': 'none'},\n"
            "    height=2.3,\n"
            ")\n"
            "g.fig.suptitle('Figure 7: Pairplot of Key Numeric Features Colored by Survival', fontsize=14, fontweight='bold', y=1.02)\n"
            "g.savefig(FIG_DIR / '07_pairplot_multivariate.png', bbox_inches='tight')\n"
            "plt.show()"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 7 (`sns.pairplot()` Multivariate View)\n"
            "- **Joint Separation:** The `Pclass` × `FareLog1p` and `Age` × `FareLog1p` panels reveal distinct survival pockets: high-fare, 1st-class passengers cluster heavily in teal (`Survived = 1`), whereas low-fare 3rd-class adults cluster in red (`Survived = 0`).\n"
            "- **Non-Linear Family Effect:** In the `FamilySize` diagonal KDE and scatter panels, survival is noticeably higher for small families (`FamilySize` 2–4) than for solo travelers (`1`) or very large families (`5+`) — a non-linear relationship that a simple Pearson correlation (`r ≈ 0.02`) misses completely!"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))\n\n"
            "# Left: Pclass x Sex Survival Matrix Heatmap\n"
            "piv = df_eda.pivot_table(index='PclassLabel', columns='Sex', values='Survived', aggfunc='mean').loc[\n"
            "    ['1st Class', '2nd Class', '3rd Class'], ['female', 'male']\n"
            "] * 100\n"
            "sns.heatmap(piv, annot=True, fmt='.1f', cmap='YlGnBu', vmin=0, vmax=100, linewidths=1,\n"
            "            cbar_kws={'label': 'Survival Rate (%)'}, ax=axes[0])\n"
            "axes[0].set_title('Survival Rate (%) by Class × Sex')\n"
            "axes[0].set_xlabel('Sex')\n"
            "axes[0].set_ylabel('Passenger Class')\n\n"
            "# Right: Survival Rate by FamilyGroup & Title\n"
            "fam_order = ['Solo (1)', 'Small (2-4)', 'Large (5+)']\n"
            "fam_grp = df_eda.groupby('FamilyGroup').agg(rate=('Survived', 'mean'), n=('Survived', 'count')).reindex(fam_order)\n"
            "bars = axes[1].bar(fam_grp.index, fam_grp['rate'] * 100, color=['#64748B', '#0D9488', '#D9534F'], width=0.5)\n"
            "axes[1].axhline(df['Survived'].mean() * 100, color=AMBER, linestyle='--', linewidth=1.5, label='Overall Avg (38.4%)')\n"
            "axes[1].set_title('Non-Linear Survival Trend by Family Size')\n"
            "axes[1].set_ylabel('Survival Rate (%)')\n"
            "axes[1].set_ylim(0, 80)\n"
            "axes[1].legend()\n"
            "for bar, (idx, row) in zip(bars, fam_grp.iterrows()):\n"
            "    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,\n"
            "                 f\"{row['rate']*100:.1f}%\\n(n={int(row['n'])})\", ha='center', va='bottom', fontsize=9.5, fontweight='bold')\n\n"
            "fig.suptitle('Figure 8: Multivariate Interactions — Class × Sex & Family Size', fontsize=14, fontweight='bold', y=1.02)\n"
            "plt.tight_layout()\n"
            "fig.savefig(FIG_DIR / '08_multivariate_interactions.png', bbox_inches='tight')\n"
            "plt.show()\n\n"
            "# Also print Title survival table\n"
            "title_tbl = df_eda.groupby('Title').agg(Passengers=('PassengerId', 'count'), Survived=('Survived', 'sum'), Survival_Rate_Pct=('Survived', lambda s: round(s.mean()*100, 2))).sort_values('Survival_Rate_Pct', ascending=False)\n"
            "display(title_tbl)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Observations — Figure 8 (Class × Sex Interaction & Family Size)\n"
            f"- **Intersection of Class & Sex:** Almost all 1st-class (**{c1_f}%**) and 2nd-class (**{c2_f}%**) women survived, whereas 3rd-class women dropped to **{c3_f}%**. Conversely, 1st-class men survived at **{c1_m}%** vs. **{c2_m}%** (2nd class) and just **{c3_m}%** (3rd class).\n"
            f"- **Inverted-U Family Size Curve:** Small families (`2–4` members) achieved a **{fam_small['survival_rate_pct']}%** survival rate (`{fam_small['survived']}/{fam_small['passengers']}`), outperforming both solo travelers (**{fam_solo['survival_rate_pct']}%**) and large families of `5+` (**{fam_large['survival_rate_pct']}%**, mostly 3rd-class households)."
        )
    )

    # Section 6: Executive Summary
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Summary of Findings & Analytical Recommendations\n\n"
            "### Key Patterns & Survival Drivers\n"
            f"1. **Gender & Evacuation Priority:** `Sex` is the single strongest survival predictor (**{sex_f['survival_rate_pct']}%** female vs. **{sex_m['survival_rate_pct']}%** male).\n"
            f"2. **Socioeconomic Class & Fare Access:** Survival tracks class sharply (**{pc1['survival_rate_pct']}%** 1st Class → **{pc2['survival_rate_pct']}%** 2nd Class → **{pc3['survival_rate_pct']}%** 3rd Class), reinforced by `Fare` (**r = +{corr['Survived']['Fare']}**) and recorded `Cabin` status (**{cab_yes['survival_rate_pct']}%** vs. **{cab_no['survival_rate_pct']}%**).\n"
            f"3. **Age & Family Structure (Non-Linear Effects):** Children (0–12) survived at **{child['survival_rate_pct']}%**, and small families (2–4 members) survived at **{fam_small['survival_rate_pct']}%**, compared to **{fam_large['survival_rate_pct']}%** for large families (5+).\n\n"
            "### Data Quality Anomalies Identified\n"
            f"- **Missing Values:** `Cabin` (**{miss['Cabin']['pct']}%** missing, informative proxy for class/deck), `Age` (**{miss['Age']['pct']}%** missing), and `Embarked` (**{miss['Embarked']['count']}** missing).\n"
            f"- **Severe Right Skew & Outliers:** `Fare` has skewness **{metrics['skewness']['Fare']}** with **{fare_out['outlier_count']} IQR outliers** (up to £{fare_out['max']:.2f}) and **{metrics['fare_zero_count']} anomalous £0 fares**.\n\n"
            "### Next Steps for Modeling\n"
            "- **Imputation:** Impute `Age` using median by `Title` × `Pclass` (rather than a global median) and `Embarked` with mode (`S`).\n"
            "- **Feature Engineering:** Retain `HasCabin`, `Title`, `FamilyGroup` (capturing the non-linear inverted-U), and `log1p(Fare)` while dropping redundant `SibSp`/`Parch` if `FamilySize` is used in linear models to prevent collinearity."
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
    }
    return nb


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    nb = create_notebook(metrics)

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    ep = ExecutePreprocessor(timeout=180, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(NOTEBOOK_PATH.parent)}})

    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Executed and saved Jupyter Notebook: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
