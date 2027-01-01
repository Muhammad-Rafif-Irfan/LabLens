# LabLens React + FastAPI migration

This migration is isolated on the `migration/react-fastapi` branch. The existing Streamlit application and `render.yaml` remain unchanged on `main`.

## Local development

### API

From the repository root:

```bash
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

API health: http://localhost:8000/health

### Frontend

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

The Vite app defaults to http://localhost:5173 and calls the API at http://localhost:8000. Set `VITE_API_URL` before building when the API is hosted elsewhere.

## Render deployment

The alternative Blueprint is `render-migration.yaml`. In Render, create a new Blueprint instance and select this file as the Blueprint path. Do not replace the existing Streamlit service until the React frontend and API have both been deployed and verified.

1. Deploy the API service from the repository root using `backend/requirements.txt`.
2. Deploy the static frontend and set `VITE_API_URL` to the API service's public HTTPS URL (no trailing slash).
3. Set the API's `FRONTEND_ORIGINS` to the deployed frontend origin for production.
4. Open the frontend and test CSV upload, demo dataset, overview, correlation, anomaly review, forecasting, what-if simulation, and PDF export.
5. Only after verification, switch the public URL / retire the Streamlit service.

## Data contract

- CSV must contain a date/time column and at least one selected numeric monetary column.
- Monetary columns are mapped as signed, income, or expense.
- Positive signed amounts represent income; negative signed amounts represent expenses.
- The correlation endpoint requires at least two mapped monetary columns.
- Anomaly flags are review leads, not proof of fraud.
- Forecasts use Ridge regression with a linear time component and weekday effects. They are estimates, not financial advice.
- What-if scenarios apply user-defined adjustments to forecast series; they are not causal predictions.

## Current limitations

- The browser keeps the selected CSV in memory and sends it to the API for each analysis request.
- There is no database, authentication, bank integration, or persistent file storage.
- Models are fitted on request; no model artifact or transaction history is persisted.
- Forecasting and scenario analysis require at least 35 daily observations.
- Correlation describes historical association, not causation.
- Deployment and end-to-end verification remain separate from the code migration itself.

See [README.md](README.md), [architecture](docs/ARCHITECTURE.md), and [machine-learning methods](docs/MACHINE_LEARNING.md) for the detailed documentation.
