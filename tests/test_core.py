import numpy as np
import pandas as pd

from core.insights import generate_insights
from core.profiling import build_quality_table, dataset_summary, numeric_columns


def test_numeric_columns_only_returns_numeric_fields():
    frame = pd.DataFrame({"measurement": [1.0, 2.0], "label": ["a", "b"], "count": [1, 2]})
    assert numeric_columns(frame) == ["measurement", "count"]


def test_quality_table_reports_missing_and_unique_values():
    frame = pd.DataFrame({"signal": [1.0, np.nan, 1.0], "group": ["A", "A", "B"]})
    quality = build_quality_table(frame).set_index("Column")
    assert quality.loc["signal", "Missing"] == 1
    assert quality.loc["signal", "Missing (%)"] == 33.33
    assert quality.loc["signal", "Unique"] == 1
    assert quality.loc["group", "Unique"] == 2


def test_dataset_summary_handles_empty_frame():
    summary = dataset_summary(pd.DataFrame())
    assert summary == {
        "rows": 0,
        "columns": 0,
        "numeric_columns": 0,
        "missing_cells": 0,
        "missing_percent": 0.0,
        "duplicate_rows": 0,
    }


def test_dataset_summary_counts_missing_and_duplicate_rows():
    frame = pd.DataFrame({"x": [1.0, 1.0, np.nan], "group": ["a", "a", "b"]})
    summary = dataset_summary(frame)
    assert summary["rows"] == 3
    assert summary["columns"] == 2
    assert summary["numeric_columns"] == 1
    assert summary["missing_cells"] == 1
    assert summary["duplicate_rows"] == 1


def test_insights_report_missing_duplicates_and_anomalies():
    frame = pd.DataFrame({
        "x": [1.0, 1.0, 2.0, np.nan],
        "y": [2.0, 2.0, 4.0, 8.0],
    })
    anomaly = pd.DataFrame({"Anomaly status": ["Typical", "Potential anomaly", "Typical", "Typical"]})
    findings = generate_insights(frame, anomaly)
    titles = [item["title"] for item in findings]
    assert any("Missing values" in title for title in titles)
    assert "Duplicate rows detected" in titles
    assert "1 potential anomaly row(s) flagged" in titles
    assert all({"category", "level", "title", "detail", "evidence"} <= item.keys() for item in findings)


def test_insights_handle_clean_data_without_anomaly_result():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["a", "b", "c"]})
    findings = generate_insights(frame)
    assert findings[0]["title"] == "No missing cells detected"
    assert all("causation" not in item["title"].lower() for item in findings)
