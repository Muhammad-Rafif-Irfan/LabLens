"""Reusable dataset profiling utilities for LabLens."""
import numpy as np
import pandas as pd

def numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric columns."""
    return frame.select_dtypes(include=np.number).columns.tolist()

def build_quality_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize type, missingness, and cardinality for each column."""
    return pd.DataFrame({
        "Column": frame.columns,
        "Type": [str(frame[column].dtype) for column in frame.columns],
        "Missing": [int(frame[column].isna().sum()) for column in frame.columns],
        "Missing (%)": [round(float(frame[column].isna().mean() * 100), 2) for column in frame.columns],
        "Unique": [int(frame[column].nunique(dropna=True)) for column in frame.columns],
    })

def dataset_summary(frame: pd.DataFrame) -> dict:
    """Return concise dataset-level metrics."""
    total_cells = int(frame.shape[0] * frame.shape[1])
    missing_cells = int(frame.isna().sum().sum())
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "numeric_columns": int(len(numeric_columns(frame))),
        "missing_cells": missing_cells,
        "missing_percent": round(missing_cells / total_cells * 100, 2) if total_cells else 0.0,
        "duplicate_rows": int(frame.duplicated().sum()),
    }
