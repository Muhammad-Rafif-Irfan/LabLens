<div align="center">
  <img src="assets/lablens-readme-header.svg" alt="LabLens — Financial monitoring and transaction intelligence" width="100%" />
</div>

# LabLens

**AI-assisted financial monitoring and transaction investigation for small businesses and finance teams.**

LabLens turns transaction CSV files into a practical review workspace. It summarizes cash flow, surfaces unusual transactions for human review, explores financial trends, compares monetary categories, and exports the completed analyses as a PDF report.

> **Branch note:** This README documents the React + FastAPI migration on `migration/react-fastapi`. The existing Streamlit implementation remains on `main`; this migration is intentionally isolated until deployment and end-to-end verification are complete.

## Product workflow

1. Upload a transaction CSV and map its date field and one or more monetary columns.
2. Classify each monetary column as **signed**, **income**, or **expense**.
3. Review income, expenses, net cash flow, and daily transaction activity.
4. Run category-aware anomaly detection and inspect the review queue.
5. Compare daily monetary categories with Pearson and Spearman correlation.
6. Forecast income, expenses, or net cash flow and compare the model with simple baselines.
7. Create dated what-if events and inspect their estimated category-level impact.
8. Export the completed analyses as a PDF financial review.

## Features

| Workspace | What it provides |
|---|---|
| **Overview** | Income, expenses, net cash flow, daily activity, and financial-column correlation |
| **Anomaly investigation** | Category-level Isolation Forest results, review queue, flagged activity timeline, and score distributions |
| **Financial trends** | Daily forecasts, category-level series, holdout metrics, and baseline comparison |
| **What-if simulator** | Dated percentage adjustments and one-time income/expense events, with category-level impact |
| **Reports** | PDF report containing the analyses that have been completed in the workspace |

An anomaly flag is a **review lead, not proof of fraud**. A forecast is an estimate, not a guarantee.

## Technology stack

![LabLens application architecture](assets/lablens-technical-architecture.webp)

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | React 18, Vite | Single-page application and workspace state |
| Charts | Recharts | Interactive charts and category comparisons |
| UI icons | lucide-react | Interface icons |
| API | FastAPI, Uvicorn | CSV upload, analysis endpoints, and report generation |
| Data processing | Pandas, NumPy | Validation, cleaning, mapping, and daily aggregation |
| Machine learning | scikit-learn | Isolation Forest anomaly detection and Ridge regression forecasting |
| Correlation | Pandas | Pearson and Spearman correlation matrices |
| PDF reporting | Matplotlib, ReportLab | Static charts, tables, and downloadable PDF |
| Deployment blueprint | Render | Separate API web service and static frontend |

### Application flow

```mermaid
flowchart TD
    A[User uploads transaction CSV] --> B[React + Vite workspace]
    B --> C[FastAPI endpoints]
    C --> D[Pandas / NumPy preprocessing]
    D --> E[Overview and daily aggregation]
    D --> F[Isolation Forest]
    D --> G[Ridge trend forecasting]
    D --> H[Pearson / Spearman correlation]
    G --> I[What-if scenario adjustments]
    E --> J[API results]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K[Recharts visualizations]
    J --> L[Matplotlib + ReportLab PDF]
```

For the detailed component map and API responsibilities, see [Architecture](docs/ARCHITECTURE.md).

## Machine-learning methods

LabLens currently uses two scikit-learn models. Both operate on the uploaded dataset during an analysis request; the MVP does not train or maintain a persistent global model.

### 1. Isolation Forest — anomaly investigation

Isolation Forest is an **unsupervised anomaly-detection** method. It isolates observations using randomly selected features and split points. Observations that are easier to isolate tend to receive more anomalous scores.

- **Model:** `sklearn.ensemble.IsolationForest`
- **Execution:** one model is fitted independently for each mapped monetary category.
- **Features:** transaction amount, signed log amount, hour, weekday, and day of month.
- **Trees:** 200 estimators.
- **Contamination:** configurable from 0.5% to 10% (default 2%); this controls the expected proportion of outliers used by the estimator.
- **Reproducibility:** fixed random state (`42`).
- **Small groups:** categories with fewer than 10 records are marked as having insufficient samples rather than being scored.

The model has no labelled fraud examples and does not establish whether a transaction is fraudulent, unauthorized, or malicious. Its output is a queue for human investigation.

### 2. Ridge regression — financial trend forecasting

The forecasting model estimates daily income, expenses, or net cash flow from historical daily totals.

- **Model:** `sklearn.linear_model.Ridge` with `alpha=10.0`.
- **Features:** a linear time index and day-of-week indicator features.
- **Validation:** chronological holdout (approximately the final 20% of the available daily observations), with expanding-window one-step predictions.
- **Baselines:** previous-day value and same-weekday value from seven days earlier.
- **Metrics:** mean absolute error (MAE) and root mean squared error (RMSE); MAE is also reported for both baselines.
- **Forecast horizon:** 7–30 days.
- **Final fit:** after evaluation, Ridge is fitted to the full available history to produce the future estimates.

The interface warns when the Ridge model does not outperform the strongest simple baseline on the holdout. This is a lightweight trend model: it does not model holidays, planned events, external economic variables, or prediction intervals. See [ML methods](docs/MACHINE_LEARNING.md) for further detail.

### Other analytical methods

- **Correlation:** Pearson measures linear co-movement; Spearman measures rank-based monotonic association. Both are computed from daily aggregated monetary columns. Correlation does not imply causation.
- **What-if simulation:** deterministic adjustments to forecast category series. Percentage events scale the selected category over a date range; one-time events add a specified amount on a date. This is a scenario calculator, not a causal model.

## CSV input

LabLens accepts a date/time column and one or more numeric monetary columns. During mapping, classify each selected column:

- **Signed:** positive values are income and negative values are expenses.
- **Income:** values are interpreted as positive income amounts.
- **Expense:** values are interpreted as expense amounts and displayed as positive expense values in analysis.

Example:

| date | sales_income | rent_expense | other_signed |
|---|---:|---:|---:|
| 2026-01-01 | 1250.00 | 250.00 | 75.00 |
| 2026-01-02 | 980.00 | 250.00 | -35.00 |
| 2026-01-03 | 1430.00 | 250.00 | 120.00 |

The example's columns should be mapped as income, expense, and signed, respectively.

**Currency:** the interface currently formats amounts as USD. Convert source values to USD before upload if they use another currency. LabLens does not perform foreign-exchange conversion.

### Minimum data requirements

- At least 10 valid dated transaction records for general analysis.
- At least 35 daily observations for forecasting and what-if scenario analysis.
- At least 3 distinct dates and 2 selected monetary columns for correlation.
- Correlation accepts up to 20 monetary columns per request.

## Getting started

This section runs the React + FastAPI migration branch locally. Requires Python 3.10+ and Node.js 18+.

### 1. Clone the migration branch

```bash
git clone --branch migration/react-fastapi https://github.com/Muhammad-Rafif-Irfan/LabLens.git
cd LabLens
```

### 2. Start the API

In the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

API health check: [http://localhost:8000/health](http://localhost:8000/health)

### 3. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). By default, the frontend calls the API at `http://localhost:8000`.

To use a different API URL, set `VITE_API_URL` before building the frontend. For example:

```bash
VITE_API_URL=https://your-api.example.com npm run build
```

### 4. Run backend tests

From the repository root, with the Python environment activated:

```bash
python -m pip install -r backend/requirements.txt pytest
python -m pytest -q
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health check |
| POST | `/api/inspect` | Inspect CSV columns and suggest date/numeric fields |
| POST | `/api/overview` | Calculate financial summary and daily cash flow |
| POST | `/api/correlation` | Calculate Pearson and Spearman matrices |
| POST | `/api/anomalies` | Run category-level anomaly detection |
| POST | `/api/forecast` | Evaluate and generate financial forecasts |
| POST | `/api/scenario` | Simulate dated what-if events |
| POST | `/api/report` | Generate a PDF from selected completed analyses |

All analysis endpoints accept CSV uploads as multipart form data. See the API implementation in `backend/main.py`.

## Project structure

```text
LabLens/
├── assets/
│   ├── lablens-readme-header.svg
│   └── lablens-architecture.svg
├── backend/
│   ├── main.py
│   └── requirements.txt
├── components/              # Legacy Streamlit UI components
├── core/
│   └── finance.py           # Shared transaction and forecasting utilities
├── docs/
│   ├── ARCHITECTURE.md
│   └── MACHINE_LEARNING.md
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   └── ...
│   └── package.json
├── tests/
│   └── test_api.py
├── MIGRATION.md
└── render-migration.yaml
```

## Deployment

The migration includes an alternative Render Blueprint in `render-migration.yaml`:

1. Create a separate Blueprint instance using that file.
2. Deploy the API service from the repository root.
3. Deploy the static frontend and set `VITE_API_URL` to the API's public HTTPS URL.
4. Set `FRONTEND_ORIGINS` on the API to the frontend's exact origin.
5. Verify upload, analysis, correlation, PDF export, and the responsive workspace before switching any public URL.

Do not replace the existing Streamlit service until the React frontend and FastAPI service have been deployed and verified. More details are in [MIGRATION.md](MIGRATION.md).

## Limitations and responsible use

- LabLens is an MVP for monitoring and investigation support, not a bank-connected service, accounting system, or fraud verdict engine.
- Anomaly scores identify unusual patterns; they do not prove fraud or wrongdoing.
- Forecasts are estimates and may be unreliable when transaction history is short, sparse, irregular, or affected by unusual events.
- Correlation describes historical association, not causation or predictive influence.
- What-if outputs reflect user-defined assumptions, not causal predictions.
- The browser keeps the selected CSV in memory and sends it to the API for each analysis request. The current migration has no database, authentication, or persistent file storage.
- Demo transactions are synthetic. Uploaded records should be checked for data quality and correct column mapping.

## Documentation

- [Application architecture](docs/ARCHITECTURE.md)
- [Machine-learning methods and evaluation](docs/MACHINE_LEARNING.md)
- [React + FastAPI migration and deployment](MIGRATION.md)

---

<div align="center">
  <sub>LabLens · Analytical decision support · Human review remains essential.</sub>
</div>
