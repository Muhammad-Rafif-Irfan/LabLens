"""Evidence-based, lightweight insight generation for LabLens."""
import numpy as np
import pandas as pd

def generate_insights(frame: pd.DataFrame, anomaly_result: pd.DataFrame | None = None) -> list[dict]:
    """Generate descriptive findings from observed data; never infer causation."""
    findings: list[dict] = []
    rows, columns = frame.shape
    missing = frame.isna().sum()
    missing_columns = missing[missing > 0].sort_values(ascending=False)
    if len(missing_columns):
        top = missing_columns.index[0]
        pct = float(missing[top] / max(rows, 1) * 100)
        findings.append({
            "category": "Data quality",
            "level": "warning" if pct >= 10 else "info",
            "title": f"Missing values in {len(missing_columns)} column(s)",
            "detail": f"{top} has {int(missing[top]):,} missing value(s) ({pct:.1f}% of rows). Review the missingness pattern before choosing an analysis method.",
            "evidence": f"{int(missing.sum()):,} missing cells across {len(missing_columns)} columns",
        })
    else:
        findings.append({
            "category": "Data quality", "level": "success",
            "title": "No missing cells detected",
            "detail": "All cells are populated. This does not rule out invalid values or measurement issues.",
            "evidence": "0 missing cells",
        })

    duplicate_count = int(frame.duplicated().sum())
    if duplicate_count:
        findings.append({
            "category": "Data quality", "level": "warning",
            "title": "Duplicate rows detected",
            "detail": "Check whether repeated rows are valid repeated measurements or accidental duplicates before removing them.",
            "evidence": f"{duplicate_count:,} duplicate row(s)",
        })

    numeric = frame.select_dtypes(include=np.number)
    usable = numeric.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    if len(usable.columns):
        skew = usable.skew(numeric_only=True).dropna()
        if len(skew):
            column = str(skew.abs().idxmax())
            value = float(skew[column])
            if abs(value) >= 1:
                direction = "right" if value > 0 else "left"
                findings.append({
                    "category": "Distribution", "level": "info",
                    "title": f"Strong {direction}-skew in {column}",
                    "detail": "The distribution is asymmetric. Consider robust summaries and inspect extreme observations before selecting statistical tests.",
                    "evidence": f"Sample skewness = {value:.2f}",
                })

        if len(usable.columns) >= 2:
            corr = usable.corr(method="pearson", min_periods=3)
            pairs = []
            names = list(corr.columns)
            for i, left in enumerate(names):
                for right in names[i + 1:]:
                    value = corr.loc[left, right]
                    if pd.notna(value):
                        pairs.append((abs(float(value)), float(value), str(left), str(right)))
            if pairs:
                magnitude, value, left, right = max(pairs, key=lambda item: item[0])
                if magnitude >= 0.7:
                    sign = "positive" if value > 0 else "negative"
                    findings.append({
                        "category": "Association", "level": "info",
                        "title": f"Strong {sign} association detected",
                        "detail": f"{left} and {right} have a strong linear association in this dataset. This is descriptive and does not establish causation.",
                        "evidence": f"Pearson r = {value:.2f}",
                    })

    if anomaly_result is not None and "Anomaly status" in anomaly_result.columns:
        count = int((anomaly_result["Anomaly status"] == "Potential anomaly").sum())
        findings.append({
            "category": "Anomaly detection",
            "level": "warning" if count else "success",
            "title": f"{count:,} potential anomaly row(s) flagged",
            "detail": "Treat flagged observations as candidates for review, not proof of measurement error or invalid experiments.",
            "evidence": f"{count:,} of {len(frame):,} rows",
        })
    return findings
