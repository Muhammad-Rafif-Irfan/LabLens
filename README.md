# LabLens

**AI-powered exploratory analysis for experimental datasets.**

LabLens helps researchers inspect CSV data, understand data quality, visualize numeric features, and identify unusual observations using machine learning.

## MVP features

- Upload and preview CSV datasets.
- Profile columns, data types, missing values, and descriptive statistics.
- Explore distributions with interactive histograms and box plots.
- Explore relationships between numeric features with scatter plots.
- Detect potentially unusual rows using Isolation Forest.
- Export a Markdown analysis report and an annotated CSV.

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

Use the sample file at `data/sample_experiment.csv` to try the application.

## Methodology and limitations

Isolation Forest is applied to selected numeric columns. Missing numeric values are median-imputed for model input; the original dataset remains unchanged in the displayed/exported result.

An anomaly is an observation that differs from learned data patterns. It is **not automatically an error, faulty measurement, or invalid experiment**. Interpret flagged rows in their scientific context.

## Tech stack

- Streamlit
- Pandas and NumPy
- Plotly
- Scikit-learn
