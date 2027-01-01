# LabLens machine-learning and analytics methods

This document describes the methods implemented in the React + FastAPI migration branch.

## Scope and execution model

LabLens does not ship a pre-trained global model. The backend fits the relevant scikit-learn estimator against the uploaded transaction dataset when the user requests an analysis. The current MVP does not persist fitted estimators or maintain a training database.

The two ML models serve different purposes:

1. Isolation Forest prioritizes unusual transactions for human review.
2. Ridge regression estimates short-term daily financial trends.

Correlation and what-if simulation are analytical features, not additional trained ML models.

## 1. Isolation Forest anomaly detection

### Purpose

Isolation Forest is an unsupervised outlier-detection algorithm. It constructs randomized isolation trees. Observations that can be isolated with fewer splits tend to be considered more anomalous.

The LabLens implementation fits a separate estimator for each mapped monetary category. This avoids directly mixing transaction categories that may have different normal amount ranges and activity patterns.

### Input features

The feature builder in `core/finance.py` creates:

| Feature | Description |
|---|---|
| `amount` | Original normalized signed transaction amount |
| `log_amount` | Signed log transform: sign(amount) × log(1 + absolute amount) |
| `hour` | Hour of day from the transaction timestamp |
| `day_of_week` | Weekday index |
| `day_of_month` | Calendar day of month |

Missing or non-finite feature values are replaced with zero by the feature-preparation function.

### Model configuration

| Parameter | Value |
|---|---:|
| Estimator | `sklearn.ensemble.IsolationForest` |
| `n_estimators` | 200 |
| `contamination` | User-configurable, 0.005–0.10; default 0.02 |
| `random_state` | 42 |
| `n_jobs` | -1 |
| Minimum records per category | 10 |

The model's `fit_predict` output labels an observation as an inlier or outlier. LabLens maps outliers to **Review** and inliers to **Typical**. The decision function score is also returned; lower values are treated as higher-priority review candidates in the current queue ordering.

### Interpretation and limitations

- The contamination setting is an estimator parameter that influences the expected outlier proportion; it is not a measured fraud rate.
- The model is unsupervised and is not trained on confirmed fraud labels.
- A legitimate large payment, a seasonal purchase, or an unusual but authorized event can be flagged.
- A transaction can be missed if its features resemble the category's usual activity.
- Categories with fewer than 10 observations are not scored by Isolation Forest.
- The model does not prove fraud, intent, authorization status, or wrongdoing.

The output should be treated as a review-prioritization aid. A human should inspect the transaction, business context, supporting documents, and authorization trail.

## 2. Ridge regression financial forecasting

### Target series

Transactions are aggregated into daily time series. Depending on the selected target, the series represents:

- **Net cash flow:** sum of signed daily amounts.
- **Income:** sum of positive daily amounts.
- **Expenses:** absolute value of the sum of negative daily amounts.

Category-level forecasts are also produced for mapped monetary columns.

### Features and estimator

The forecasting function uses a Ridge regression model:

```python
Ridge(alpha=10.0)
```

The feature matrix contains:

- A linear time index measured in days from the start of the series.
- Day-of-week indicator features (six indicators, with one weekday as the reference category).

Ridge regularization reduces coefficient magnitude and helps stabilize the linear fit. It does not automatically discover complex seasonal patterns or nonlinear business dynamics.

### Chronological holdout evaluation

The implementation uses a time-ordered holdout rather than randomly shuffling observations:

1. Use approximately the first 80% of daily observations for the initial training window (with a minimum training window of 28 days).
2. Predict each holdout day one step ahead, refitting on the history available before that day.
3. Calculate the trend model's MAE and RMSE.
4. Calculate baseline MAE for:
   - **Last-day baseline:** use the previous day's value.
   - **Weekly seasonal baseline:** use the value from seven days earlier.
5. Fit Ridge on the full available history and generate the requested future horizon.

The forecast horizon is limited to 7–30 days, and the series needs at least 35 daily observations.

### Metrics

Mean absolute error:

```text
MAE = mean(abs(actual - predicted))
```

Root mean squared error:

```text
RMSE = sqrt(mean((actual - predicted) ** 2))
```

MAE is reported for Ridge and both baselines. The UI compares Ridge MAE with the lower of the two baseline MAEs. If Ridge does not outperform that baseline, the result is marked as low-confidence.

### Limitations

- The feature set includes only linear time and weekday effects.
- No holiday calendar, known bills, planned campaigns, supplier changes, macroeconomic variables, or external regressors are included.
- No prediction intervals or calibrated uncertainty estimates are produced.
- Sparse, short, or highly irregular series may produce unstable forecasts.
- A model that performs well on one uploaded dataset may not generalize to another business or period.

Forecasts are exploratory estimates and should not be treated as guaranteed cash-flow outcomes.

## 3. Correlation analysis

Correlation is calculated from daily totals for the selected monetary columns.

- **Pearson correlation** measures linear association.
- **Spearman correlation** measures rank-based monotonic association.

The backend returns both matrices and ranks the category pairs by the absolute Pearson coefficient for the strongest-relationships list. Missing daily category values are filled with zero after aggregation.

Correlation is descriptive. It does not demonstrate that one category causes another to change, and it is not used as a forecasting feature in the current MVP.

## 4. What-if scenario simulation

What-if simulation is deterministic arithmetic applied to category-level forecast series:

- Percentage events multiply the selected category's forecast values over the specified date range.
- One-time income or expense events add a user-entered amount on a selected date.
- Baseline and adjusted category totals are combined into overall income, expenses, and net cash flow.

This is not a causal model. The result answers “what would the forecast look like under these user-entered assumptions?” rather than predicting that an event will actually occur or produce the stated effect.

## Reproducibility

- Isolation Forest uses `random_state=42`.
- Ridge regression is deterministic for the current feature and data pipeline.
- Model settings and transformations are defined in `backend/main.py` and `core/finance.py`.
- Regression tests are in `tests/test_api.py` and `tests/test_finance.py`.

For setup and API details, see the main [README](../README.md) and [architecture documentation](ARCHITECTURE.md).
