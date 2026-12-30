# LabLens

**AI-powered exploratory analysis for experimental datasets.**

LabLens helps researchers inspect CSV data, understand data quality, visualize numeric features, identify unusual observations, explore correlations, and create baseline time-series forecasts.

## MVP features

- Upload and preview CSV datasets.
- Profile columns, data types, missing values, duplicate rows, and descriptive statistics.
- Generate evidence-based insights about data quality, distribution shape, and strong pairwise associations.
- Explore distributions with interactive histograms and box plots.
- Explore relationships between numeric features with scatter plots.
- Detect potentially unusual rows using Isolation Forest.
- Explore pairwise numeric relationships with Pearson or Spearman correlation.
- Forecast one numeric time-series variable using lagged observations and Random Forest regression.
- Compare forecasting MAE with a last-observation (naive) baseline.
- Export a Markdown analysis report, annotated dataset, and forecast CSV.

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Muhammad-Rafif-Irfan/LabLens.git
cd LabLens
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Sample dataset

Two sample files are included:\n\n- `data/sample_experiment.csv` for general data exploration and anomaly detection.\n- `data/sample_timeseries.csv` for correlation analysis and time-series forecasting. It contains synthetic daily measurements for demonstration, not real scientific observations.

## Insight Engine

The Insight Engine uses deterministic checks and descriptive statistics to surface missingness, duplicate rows, strongly skewed numeric distributions, strong Pearson associations, and the output of a completed anomaly run. Findings include supporting evidence and are prompts for human review, not causal claims or scientific conclusions.

## Project structure

- `app.py` — Streamlit application and workflow orchestration.
- `core/profiling.py` — reusable dataset profiling functions.
- `core/insights.py` — evidence-based descriptive insight generation.
- `components/theme.py` — shared visual theme.

## Methodology and limitations

### Anomaly detection

Isolation Forest is applied to selected numeric columns. Missing numeric values are median-imputed for model input; the original dataset remains unchanged in the displayed/exported result. An anomaly is not automatically an error, faulty measurement, or invalid experiment. Interpret flagged rows in their scientific context.

### Correlation analysis

Pearson correlation measures linear association; Spearman correlation measures monotonic association using ranks. Pairwise missing values are excluded. Correlation does not establish causation, and results can be sensitive to outliers and sample size.

### Time-series forecasting

The forecasting MVP uses a univariate Random Forest regressor with lagged observations. Rows are sorted by a selected date/time column, or kept in their existing order when no time column is available. The final 20% of lagged observations are held out chronologically for one-step-ahead evaluation. MAE and RMSE are reported alongside a naive last-observation baseline. Future values are generated recursively.

This is a baseline forecasting feature, not an automatic model-selection system. It does not explicitly model seasonality, external variables, uncertainty intervals, or structural changes. Forecasts require meaningful chronological ordering and should be interpreted in the context of the experiment.

## Tech stack

- Streamlit
- Pandas and NumPy
- Plotly
- Scikit-learn
