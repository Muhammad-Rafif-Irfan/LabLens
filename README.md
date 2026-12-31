# LabLens

**AI-assisted financial monitoring and transaction investigation.**

LabLens helps small businesses and finance teams review transaction records, identify unusual activity, and explore short-term financial trends through an accessible CSV-based workspace.

## Product workflow

1. Upload a transaction CSV containing a date/time field and a signed numeric amount.
2. Review income, expenses, net cash flow, and transaction activity.
3. Run anomaly detection to surface transactions that differ from the dataset's overall pattern.
4. Explore daily income, expense, or net cash-flow trends and evaluate estimates against simple baselines.
5. Export a financial review summary and cleaned transaction data.

## Features

- **Landing page:** product overview, workflow explanation, and Start demo entry point.
- **Financial overview:** income, expenses, net cash flow, and daily activity.
- **Anomaly investigation:** Isolation Forest review queue using amount magnitude and transaction-time features.
- **Financial trend prediction:** daily aggregation and a Ridge trend model with weekday effects.
- **Holdout evaluation:** chronological validation compared with last-day and weekly seasonal baselines.
- **Transaction register:** searchable view of uploaded records.
- **Reports:** downloadable PDF financial review with charts, containing only analyses run by the user, plus cleaned transaction data and forecast CSV.

## CSV format

The MVP expects:
- One date/time column.
- One numeric **signed amount** column: positive values represent income and negative values represent expenses.

Example:

| date | amount | category |
|---|---:|---|
| 2026-01-01 | 1250.00 | Sales |
| 2026-01-01 | -250.00 | Supplies |

The app allows users to map the date and amount columns. LabLens displays monetary values as US dollars (USD). Uploaded signed amounts are interpreted as USD; convert other currencies before uploading. The app does not perform foreign-exchange conversion.

## Forecasting methodology

Transactions are aggregated into daily income, expense, or net cash-flow series. A Ridge regression model uses a linear time component and day-of-week effects. Evaluation uses a chronological holdout and compares the model's MAE with last-day and same-weekday baselines. The future estimate is generated from the fitted trend model rather than recursively feeding predictions back into itself.

The forecast is exploratory. It does not account for known upcoming bills, one-off events, planned business changes, or external economic conditions. If the model does not outperform the simple baselines on the holdout, the interface explicitly warns that the estimate is low-confidence.

## Anomaly detection methodology

Isolation Forest uses transaction amount magnitude, hour, weekday, and day of month to identify unusual records. The review queue is a prioritization aid, not a fraud classifier. An unusual transaction may be legitimate, and a flagged record must be reviewed in context. The model does not establish fraud, unauthorized activity, or wrongdoing.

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

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## Project structure

- `app.py` — landing page and financial workspace.
- `core/finance.py` — transaction preparation, anomaly features, and trend forecasting.
- `components/theme.py` — shared visual theme.
- `tests/` — unit tests.

## Limitations

LabLens is an MVP for financial monitoring and investigation support. It is not a bank-connected service, accounting system, fraud verdict engine, or financial advice. Demo data is synthetic. Results depend on the quality, completeness, and meaning of uploaded records.
