"""Generate the polished PDF Report of Findings (reports/Titanic_EDA_Report.pdf)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT_DIR / "data" / "processed" / "eda_summary_metrics.json"
FIG_DIR = ROOT_DIR / "reports" / "figures"
PDF_PATH = ROOT_DIR / "reports" / "Titanic_EDA_Report.pdf"

NAVY = colors.HexColor("#1E3A5F")
TEAL = colors.HexColor("#0D9488")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
AMBER = colors.HexColor("#D97706")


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


def scaled_image(img_path: Path, max_width: float, max_height: float) -> Image:
    """Create a ReportLab Image scaled proportionally within max bounds."""
    with PILImage.open(img_path) as pil_img:
        w, h = pil_img.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(img_path), width=w * ratio, height=h * ratio)


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#E2E8F0"),
        ),
        "h1": ParagraphStyle(
            "Heading1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "Heading2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=TEAL,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=SLATE,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            textColor=SLATE,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=3.5,
        ),
        "kpi_val": ParagraphStyle(
            "KPIVal",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=17,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "kpi_lbl": ParagraphStyle(
            "KPILbl",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=6,
        ),
    }


def add_header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        0.65 * inch,
        0.42 * inch,
        "Data Analyst Internship — Task 5: Exploratory Data Analysis (Titanic Dataset)",
    )
    canvas.drawRightString(letter[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf(metrics: dict) -> Path:
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title="Titanic Exploratory Data Analysis Report",
        author="Data Analyst Internship - Task 5",
    )
    st = build_styles()
    story = []
    usable_w = letter[0] - 1.3 * inch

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
    c3_m = _pclass_sex_rate(metrics["survival_by_pclass_sex"], 3, "male")
    age_out = metrics["age_outliers"]
    fare_out = metrics["fare_outliers"]
    miss = metrics["missing_values"]
    corr = metrics["correlation_pearson"]

    # Banner Header
    banner_data = [
        [
            Paragraph("Exploratory Data Analysis (EDA) Report", st["title"]),
        ],
        [
            Paragraph(
                "Task 5 Deliverable | Dataset: Titanic Passenger Manifest (n = 891) | Tools: Python (Pandas, NumPy, Matplotlib, Seaborn)",
                st["subtitle"],
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[usable_w])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 14),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # KPI Strip
    kpi_cells = [
        [
            Paragraph(f"{metrics['shape']['rows']}", st["kpi_val"]),
            Paragraph(f"{metrics['overall_survival_rate_pct']}%", st["kpi_val"]),
            Paragraph(f"{sex_f['survival_rate_pct']}% vs {sex_m['survival_rate_pct']}%", st["kpi_val"]),
            Paragraph(f"£{fare_out['median']:.2f}", st["kpi_val"]),
            Paragraph(f"{miss['Cabin']['pct']}%", st["kpi_val"]),
        ],
        [
            Paragraph("Passenger Records", st["kpi_lbl"]),
            Paragraph(f"Overall Survival ({metrics['overall_survived']}/891)", st["kpi_lbl"]),
            Paragraph("Female vs Male Survival", st["kpi_lbl"]),
            Paragraph(f"Median Fare (Skew {metrics['skewness']['Fare']})", st["kpi_lbl"]),
            Paragraph("Cabin Missingness", st["kpi_lbl"]),
        ],
    ]
    kpi_table = Table(kpi_cells, colWidths=[usable_w / 5.0] * 5)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 10))

    # Section 1: Structural & Data Quality Audit
    story.append(Paragraph("1. Executive Overview & Structural Audit (.info, .describe, .value_counts)", st["h1"]))
    story.append(
        Paragraph(
            f"The Titanic training manifest contains <b>{metrics['shape']['rows']} rows</b> and "
            f"<b>{metrics['shape']['columns']} columns</b> with <b>{metrics['duplicates']} duplicate records</b>. "
            f"Overall survival was <b>{metrics['overall_survival_rate_pct']}%</b> ({metrics['overall_survived']} survived, "
            f"{metrics['overall_perished']} perished). Profiling with <code>.info()</code>, <code>.describe()</code>, and "
            f"<code>.value_counts()</code> surfaced significant missingness in <b>Cabin ({miss['Cabin']['pct']}%)</b> and "
            f"<b>Age ({miss['Age']['pct']}%)</b>, plus extreme right-skewness in <b>Fare (skew = {metrics['skewness']['Fare']})</b> "
            f"and <b>{metrics['fare_zero_count']} zero-fare anomalies</b>.",
            st["body"],
        )
    )

    audit_rows = [
        ["Metric / Feature", "Key Finding", "Analytical Implication"],
        ["Target: Survived", f"342 Survived (38.38%) vs. 549 Perished (61.62%)", "Moderate class imbalance; evaluate precision/recall & ROC-AUC"],
        ["Cabin (Missing)", f"{miss['Cabin']['count']} missing ({miss['Cabin']['pct']}%)", "Informative missingness (HasCabin survival: 66.67% vs 29.99%)"],
        ["Age (Missing & Range)", f"{miss['Age']['count']} missing ({miss['Age']['pct']}%), Median {age_out['median']}y", "Impute by Title x Pclass median rather than global median"],
        ["Embarked (Missing)", f"{miss['Embarked']['count']} missing ({miss['Embarked']['pct']}%)", "Safe to impute with mode 'S' (72.4% of manifest)"],
        ["Fare (Skew & Outliers)", f"Median £{fare_out['median']:.2f}, Max £{fare_out['max']:.2f}, {fare_out['outlier_count']} IQR outliers", "Apply np.log1p(Fare) (reduces skew 4.79 -> 0.395)"],
    ]
    audit_tbl = Table(audit_rows, colWidths=[1.45 * inch, 2.55 * inch, usable_w - 4.0 * inch])
    audit_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("LEADING", (0, 0), (-1, -1), 11.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(audit_tbl)
    story.append(Spacer(1, 8))

    # Figure 1
    story.append(
        KeepTogether(
            [
                Paragraph("2. Univariate Distributions & Outlier Detection", st["h1"]),
                scaled_image(FIG_DIR / "01_univariate_distributions.png", usable_w, 3.6 * inch),
                Paragraph("Figure 1: Age and Fare Histograms (with KDE) and IQR Boxplots.", st["caption"]),
                Paragraph(
                    f"• <b>Age:</b> Unimodal with mild right skew (skew = {metrics['skewness']['Age']}), centered around a median of "
                    f"<b>{age_out['median']} years</b> (IQR {age_out['q1']}–{age_out['q3']}), with {age_out['outlier_count']} upper-tail outliers above {age_out['upper_fence']}y.",
                    st["bullet"],
                ),
                Paragraph(
                    f"• <b>Fare:</b> Heavily right-skewed (skew = {metrics['skewness']['Fare']}); 50% of passengers paid <= £{fare_out['median']:.2f}, "
                    f"while {fare_out['outlier_count']} outliers ({fare_out['outlier_pct']}%) exceed £{fare_out['upper_fence']:.2f} up to £{fare_out['max']:.2f}.",
                    st["bullet"],
                ),
            ]
        )
    )

    story.append(PageBreak())

    # Figure 2 & Figure 3
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "02_categorical_distributions.png", usable_w, 2.3 * inch),
                Paragraph("Figure 2: Categorical Passenger Composition (Outcome, Class, Sex, Embarkation).", st["caption"]),
                Paragraph(
                    f"• Over half of the manifest traveled in <b>3rd Class ({pc3['passengers']} passengers, 55.1%)</b>, "
                    f"<b>64.8% were male</b>, and <b>72.4% embarked at Southampton (S)</b>.",
                    st["bullet"],
                ),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        KeepTogether(
            [
                Paragraph("3. Bivariate Analysis: Survival Drivers, Boxplots & Scatterplots", st["h1"]),
                scaled_image(FIG_DIR / "03_survival_categorical_drivers.png", usable_w, 3.55 * inch),
                Paragraph("Figure 3: Survival Rates Across Sex, Passenger Class, Embarkation Port, and Cabin Recording.", st["caption"]),
                Paragraph(
                    f"• <b>Sex:</b> Females survived at <b>{sex_f['survival_rate_pct']}%</b> ({sex_f['survived']}/{sex_f['passengers']}) vs. "
                    f"<b>{sex_m['survival_rate_pct']}%</b> ({sex_m['survived']}/{sex_m['passengers']}) for males (~3.9x gap).",
                    st["bullet"],
                ),
                Paragraph(
                    f"• <b>Class & Cabin Proxy:</b> 1st Class led at <b>{pc1['survival_rate_pct']}%</b> vs. 2nd Class (<b>{pc2['survival_rate_pct']}%</b>) "
                    f"and 3rd Class (<b>{pc3['survival_rate_pct']}%</b>). Cherbourg (<b>{emb_c['survival_rate_pct']}%</b>) outperformed Southampton "
                    f"(<b>{emb_s['survival_rate_pct']}%</b>) due to higher 1st-class share, and having a recorded cabin doubled survival "
                    f"(<b>{cab_yes['survival_rate_pct']}%</b> vs. <b>{cab_no['survival_rate_pct']}%</b>).",
                    st["bullet"],
                ),
            ]
        )
    )

    story.append(PageBreak())

    # Figure 4 & Figure 5
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "04_age_fare_by_survival_boxplots.png", usable_w, 2.75 * inch),
                Paragraph("Figure 4: Age & Log(1 + Fare) Boxplots Stratified by Class and Survival.", st["caption"]),
                Paragraph(
                    f"• <b>Age & Fare Separation:</b> Within every passenger class, survivors trend younger (children 0–12 survived at "
                    f"<b>{child['survival_rate_pct']}%</b> vs. seniors 60+ at <b>{senior['survival_rate_pct']}%</b>) and paid higher median fares.",
                    st["bullet"],
                ),
            ]
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "05_age_vs_fare_scatterplot.png", usable_w, 2.85 * inch),
                Paragraph("Figure 5: Age vs. Fare Scatterplots (Raw and Log-Transformed) Colored by Survival.", st["caption"]),
                Paragraph(
                    f"• <b>Anomalies & Clusters:</b> All £512.33 1st-class outliers survived, and a clear child-survival band appears at Age < 10. "
                    f"Conversely, <b>{metrics['fare_zero_count']} zero-fare records</b> cluster among adult males with very low survival.",
                    st["bullet"],
                ),
            ]
        )
    )

    story.append(PageBreak())

    # Section 4: Multivariate (Figures 6, 7, 8)
    story.append(Paragraph("4. Multivariate Analysis: Heatmap, VIF & Pairplot", st["h1"]))
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "06_correlation_heatmap_and_vif.png", usable_w, 2.9 * inch),
                Paragraph("Figure 6: Pearson Correlation Heatmap & Variance Inflation Factor (VIF) Audit.", st["caption"]),
                Paragraph(
                    f"• <b>Correlations:</b> <code>Pclass</code> (r = <b>{corr['Survived']['Pclass']}</b>), <code>HasCabin</code> (r = +0.32), "
                    f"and <code>Fare</code> (r = <b>+{corr['Survived']['Fare']}</b>) show the strongest linear associations with survival. "
                    f"<code>Pclass</code> and <code>Fare</code> correlate at r = <b>{corr['Pclass']['Fare']}</b>.",
                    st["bullet"],
                ),
                Paragraph(
                    "• <b>Multicollinearity:</b> All base numeric predictors exhibit VIF < 2.0 (well below the 5.0 threshold), confirming minimal collinearity unless derived <code>FamilySize</code> is kept alongside raw <code>SibSp</code>/<code>Parch</code>.",
                    st["bullet"],
                ),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "07_pairplot_multivariate.png", usable_w, 3.65 * inch),
                Paragraph("Figure 7: Seaborn Pairplot of Core Numeric Features Colored by Survival.", st["caption"]),
                Paragraph(
                    "• <b>Non-Linear Signals:</b> The pairplot reveals that survival rises for small families (2–4 members) and drops sharply for large families (5+) — a non-linear inverted-U pattern missed by linear correlation.",
                    st["bullet"],
                ),
            ]
        )
    )

    story.append(PageBreak())

    # Figure 8 & Final Summary
    story.append(
        KeepTogether(
            [
                scaled_image(FIG_DIR / "08_multivariate_interactions.png", usable_w, 2.7 * inch),
                Paragraph("Figure 8: Class × Sex Survival Matrix and Non-Linear Family Size Survival Curve.", st["caption"]),
                Paragraph(
                    f"• <b>Class × Sex Interaction:</b> 1st-class females (<b>{c1_f}%</b>) and 2nd-class females (<b>{c2_f}%</b>) survived almost universally, "
                    f"while 3rd-class females fell to <b>{c3_f}%</b>. Male survival dropped from <b>{c1_m}%</b> (1st Class) to <b>{c3_m}%</b> (3rd Class).",
                    st["bullet"],
                ),
                Paragraph(
                    f"• <b>Family Size Curve:</b> Small families (2–4) survived at <b>{fam_small['survival_rate_pct']}%</b>, outperforming solo travelers "
                    f"(<b>{fam_solo['survival_rate_pct']}%</b>) and large 5+ families (<b>{fam_large['survival_rate_pct']}%</b>).",
                    st["bullet"],
                ),
            ]
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Summary of Findings & Modeling Recommendations", st["h1"]))
    summary_bullets = [
        f"<b>Primary Survival Drivers:</b> Gender (Female {sex_f['survival_rate_pct']}% vs. Male {sex_m['survival_rate_pct']}%) and Passenger Class (1st {pc1['survival_rate_pct']}% vs. 3rd {pc3['survival_rate_pct']}%) dominate survival outcomes, followed by Age (Children {child['survival_rate_pct']}%) and Fare.",
        f"<b>Informative Missingness:</b> Cabin absence (77.1% missing) strongly predicts lower class and lower survival ({cab_no['survival_rate_pct']}% vs. {cab_yes['survival_rate_pct']}%); retain a binary <code>HasCabin</code> indicator before dropping raw <code>Cabin</code>.",
        f"<b>Skewness & Outliers:</b> Transform <code>Fare</code> using <code>np.log1p(Fare)</code> (skewness drops {metrics['skewness']['Fare']} -> {metrics['fare_log1p_skew']}) and inspect the {metrics['fare_zero_count']} zero-fare records.",
        "<b>Recommended Feature Engineering:</b> Extract honorific <code>Title</code> from <code>Name</code> for group-wise <code>Age</code> imputation, bin <code>FamilySize</code> into Solo / Small (2–4) / Large (5+) to capture the non-linear effect, and drop redundant raw columns when training linear models.",
    ]
    for b in summary_bullets:
        story.append(Paragraph(f"• {b}", st["bullet"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    return PDF_PATH


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    out_path = generate_pdf(metrics)
    print(f"Generated PDF report: {out_path}")


if __name__ == "__main__":
    main()
