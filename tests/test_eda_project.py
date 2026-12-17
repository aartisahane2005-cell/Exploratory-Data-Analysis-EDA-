"""Automated verification tests for Task 5 Titanic EDA deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_raw_and_enriched_datasets():
    raw_path = ROOT_DIR / "data" / "raw" / "titanic.csv"
    enriched_path = ROOT_DIR / "data" / "processed" / "titanic_eda_enriched.csv"
    metrics_path = ROOT_DIR / "data" / "processed" / "eda_summary_metrics.json"

    assert raw_path.exists(), "Raw titanic.csv missing"
    assert enriched_path.exists(), "Enriched dataset missing"
    assert metrics_path.exists(), "Summary metrics JSON missing"

    raw = pd.read_csv(raw_path)
    enriched = pd.read_csv(enriched_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert raw.shape == (891, 12)
    assert len(enriched) == 891
    assert {"FamilySize", "IsAlone", "HasCabin", "Title", "FareLog1p"}.issubset(
        enriched.columns
    )
    assert metrics["shape"] == {"rows": 891, "columns": 12}
    assert metrics["overall_survived"] == int(raw["Survived"].sum())
    assert all(row["vif"] < 5.0 for row in metrics["vif"])


def test_executed_notebook_has_outputs_and_no_errors():
    nb_path = ROOT_DIR / "notebooks" / "Titanic_EDA.ipynb"
    assert nb_path.exists(), "Titanic_EDA.ipynb missing"

    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10

    image_outputs = 0
    for idx, cell in enumerate(code_cells):
        assert cell.execution_count is not None, f"Code cell {idx} was not executed"
        for out in cell.outputs:
            assert out.output_type != "error", f"Cell {idx} raised error: {out.ename}: {out.evalue}"
            if out.output_type == "display_data" and "image/png" in out.data:
                image_outputs += 1

    assert image_outputs >= 8, f"Expected >= 8 embedded chart PNGs, found {image_outputs}"


def test_all_figures_and_pdf_report_exist():
    fig_dir = ROOT_DIR / "reports" / "figures"
    expected_figs = [
        "01_univariate_distributions.png",
        "02_categorical_distributions.png",
        "03_survival_categorical_drivers.png",
        "04_age_fare_by_survival_boxplots.png",
        "05_age_vs_fare_scatterplot.png",
        "06_correlation_heatmap_and_vif.png",
        "07_pairplot_multivariate.png",
        "08_multivariate_interactions.png",
    ]
    for name in expected_figs:
        p = fig_dir / name
        assert p.exists(), f"Missing figure: {p}"
        with Image.open(p) as im:
            w, h = im.size
            assert w >= 800 and h >= 400, f"Unexpectedly small image {name}: {w}x{h}"

    pdf_path = ROOT_DIR / "reports" / "Titanic_EDA_Report.pdf"
    assert pdf_path.exists(), "PDF report missing"
    data = pdf_path.read_bytes()
    assert data.startswith(b"%PDF-"), "Output is not a valid PDF"
    assert len(data) > 50_000, f"PDF report suspiciously small ({len(data)} bytes)"
