"""Prepare and profile the Titanic dataset for Task 5 Exploratory Data Analysis."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT_DIR / "data" / "raw" / "titanic.csv"
ENRICHED_PATH = ROOT_DIR / "data" / "processed" / "titanic_eda_enriched.csv"
METRICS_PATH = ROOT_DIR / "data" / "processed" / "eda_summary_metrics.json"

TITANIC_CSV_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


def fetch_or_load_raw_titanic() -> pd.DataFrame:
    """Load the raw Titanic CSV locally, download it if absent, or fall back to seaborn."""
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists():
        return pd.read_csv(RAW_PATH)

    try:
        urllib.request.urlretrieve(TITANIC_CSV_URL, RAW_PATH)
        df = pd.read_csv(RAW_PATH)
        if len(df) == 891 and "Survived" in df.columns:
            return df
    except Exception:
        pass

    # Offline fallback normalized to standard Kaggle Titanic schema
    sb_df = sns.load_dataset("titanic")
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, len(sb_df) + 1),
            "Survived": sb_df["survived"].astype(int),
            "Pclass": sb_df["pclass"].astype(int),
            "Name": [f"Passenger {i}" for i in range(1, len(sb_df) + 1)],
            "Sex": sb_df["sex"].astype(str),
            "Age": sb_df["age"],
            "SibSp": sb_df["sibsp"].astype(int),
            "Parch": sb_df["parch"].astype(int),
            "Ticket": [f"TKT-{i:04d}" for i in range(1, len(sb_df) + 1)],
            "Fare": sb_df["fare"],
            "Cabin": sb_df["deck"].astype(object).where(sb_df["deck"].notna(), np.nan),
            "Embarked": sb_df["embarked"],
        }
    )
    df.to_csv(RAW_PATH, index=False)
    return df


def extract_title(name: str) -> str:
    """Extract normalized passenger honorific title from Name."""
    if not isinstance(name, str) or "," not in name or "." not in name:
        return "Other"
    raw_title = name.split(",", 1)[1].split(".", 1)[0].strip()
    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Royalty/Title",
        "Countess": "Royalty/Title",
        "the Countess": "Royalty/Title",
        "Sir": "Royalty/Title",
        "Jonkheer": "Royalty/Title",
        "Don": "Royalty/Title",
        "Dona": "Royalty/Title",
        "Capt": "Officer",
        "Col": "Officer",
        "Major": "Officer",
        "Dr": "Professional",
        "Rev": "Professional",
    }
    normalized = mapping.get(raw_title, raw_title)
    if normalized in {"Mr", "Miss", "Mrs", "Master"}:
        return normalized
    return "Rare/Other"


def enrich_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Add non-destructive engineered features for exploratory pattern analysis."""
    enriched = df.copy()
    enriched["SurvivedLabel"] = enriched["Survived"].map({0: "Perished", 1: "Survived"})
    enriched["PclassLabel"] = enriched["Pclass"].map(
        {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
    )
    enriched["FamilySize"] = enriched["SibSp"] + enriched["Parch"] + 1
    enriched["IsAlone"] = (enriched["FamilySize"] == 1).astype(int)
    enriched["FamilyGroup"] = pd.cut(
        enriched["FamilySize"],
        bins=[0, 1, 4, 20],
        labels=["Solo (1)", "Small (2-4)", "Large (5+)"],
    ).astype(str)
    enriched["HasCabin"] = enriched["Cabin"].notna().astype(int)
    enriched["Deck"] = (
        enriched["Cabin"]
        .dropna()
        .astype(str)
        .str[0]
        .reindex(enriched.index)
        .fillna("Unknown")
    )
    enriched["Title"] = enriched["Name"].apply(extract_title)
    enriched["AgeGroup"] = pd.cut(
        enriched["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=[
            "Child (0-12)",
            "Teen (13-18)",
            "Young Adult (19-35)",
            "Adult (36-60)",
            "Senior (60+)",
        ],
    ).astype(object)
    enriched["FareLog1p"] = np.log1p(enriched["Fare"])
    return enriched


def compute_iqr_outliers(series: pd.Series) -> dict:
    """Compute IQR fence bounds and outlier count for a numeric series."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = clean[(clean < lower) | (clean > upper)]
    return {
        "q1": round(q1, 4),
        "median": round(float(clean.median()), 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower, 4),
        "upper_fence": round(upper, 4),
        "outlier_count": int(len(outliers)),
        "outlier_pct": round(float(len(outliers) / len(clean) * 100), 2),
        "min": round(float(clean.min()), 4),
        "max": round(float(clean.max()), 4),
    }


def compute_vif_table(df: pd.DataFrame) -> list[dict]:
    """Compute Variance Inflation Factor across complete numeric predictors."""
    cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    sub = df[cols].dropna().astype(float)
    corr_inv = np.linalg.inv(sub.corr().values)
    vifs = []
    for idx, col in enumerate(cols):
        vifs.append({"feature": col, "vif": round(float(corr_inv[idx, idx]), 3)})
    return vifs


def compute_summary_metrics(raw_df: pd.DataFrame, enriched_df: pd.DataFrame) -> dict:
    """Compute comprehensive, verified summary metrics for reporting and testing."""
    missing = {
        col: {
            "count": int(raw_df[col].isna().sum()),
            "pct": round(float(raw_df[col].isna().mean() * 100), 2),
        }
        for col in raw_df.columns
        if raw_df[col].isna().sum() > 0
    }

    numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    skewness = {col: round(float(raw_df[col].skew()), 3) for col in numeric_cols}
    corr_matrix = (
        raw_df[numeric_cols].corr(method="pearson").round(3).to_dict()
    )

    def survival_breakdown(group_col: str) -> list[dict]:
        grouped = (
            enriched_df.groupby(group_col, dropna=False)
            .agg(
                passengers=("PassengerId", "count"),
                survived=("Survived", "sum"),
                survival_rate=("Survived", "mean"),
                median_fare=("Fare", "median"),
                median_age=("Age", "median"),
            )
            .reset_index()
        )
        rows = []
        for _, row in grouped.iterrows():
            raw_val = row[group_col]
            if pd.isna(raw_val):
                group_label = "Missing"
            elif isinstance(raw_val, (int, np.integer)) or (
                isinstance(raw_val, (float, np.floating)) and float(raw_val).is_integer()
            ):
                group_label = str(int(raw_val))
            else:
                group_label = str(raw_val)
            rows.append(
                {
                    "group": group_label,
                    "passengers": int(row["passengers"]),
                    "survived": int(row["survived"]),
                    "survival_rate_pct": round(float(row["survival_rate"] * 100), 2),
                    "median_fare": round(float(row["median_fare"]), 2)
                    if pd.notna(row["median_fare"])
                    else None,
                    "median_age": round(float(row["median_age"]), 2)
                    if pd.notna(row["median_age"])
                    else None,
                }
            )
        return rows

    sex_pclass = (
        enriched_df.groupby(["Pclass", "Sex"])
        .agg(passengers=("PassengerId", "count"), survival_rate=("Survived", "mean"))
        .reset_index()
    )
    sex_pclass_list = [
        {
            "pclass": int(r["Pclass"]),
            "sex": str(r["Sex"]),
            "passengers": int(r["passengers"]),
            "survival_rate_pct": round(float(r["survival_rate"] * 100), 2),
        }
        for _, r in sex_pclass.iterrows()
    ]

    metrics = {
        "shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
        "duplicates": int(raw_df.duplicated().sum()),
        "overall_survived": int(raw_df["Survived"].sum()),
        "overall_perished": int((raw_df["Survived"] == 0).sum()),
        "overall_survival_rate_pct": round(float(raw_df["Survived"].mean() * 100), 2),
        "missing_values": missing,
        "skewness": skewness,
        "fare_zero_count": int((raw_df["Fare"] == 0).sum()),
        "age_outliers": compute_iqr_outliers(raw_df["Age"]),
        "fare_outliers": compute_iqr_outliers(raw_df["Fare"]),
        "fare_log1p_skew": round(float(enriched_df["FareLog1p"].skew()), 3),
        "correlation_pearson": corr_matrix,
        "vif": compute_vif_table(raw_df),
        "survival_by_sex": survival_breakdown("Sex"),
        "survival_by_pclass": survival_breakdown("Pclass"),
        "survival_by_embarked": survival_breakdown("Embarked"),
        "survival_by_family_group": survival_breakdown("FamilyGroup"),
        "survival_by_has_cabin": survival_breakdown("HasCabin"),
        "survival_by_title": survival_breakdown("Title"),
        "survival_by_age_group": survival_breakdown("AgeGroup"),
        "survival_by_pclass_sex": sex_pclass_list,
    }
    return metrics


def main() -> None:
    raw_df = fetch_or_load_raw_titanic()
    enriched_df = enrich_for_eda(raw_df)
    ENRICHED_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(ENRICHED_PATH, index=False)

    metrics = compute_summary_metrics(raw_df, enriched_df)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Raw dataset saved to: {RAW_PATH} ({raw_df.shape[0]} rows x {raw_df.shape[1]} cols)")
    print(f"Enriched dataset saved to: {ENRICHED_PATH}")
    print(f"Summary metrics saved to: {METRICS_PATH}")
    print(
        f"Survival rate: {metrics['overall_survival_rate_pct']}% "
        f"({metrics['overall_survived']}/{metrics['shape']['rows']})"
    )


if __name__ == "__main__":
    main()
