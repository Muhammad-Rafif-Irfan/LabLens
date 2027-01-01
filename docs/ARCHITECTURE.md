# LabLens application architecture

This document describes the React + FastAPI migration on `migration/react-fastapi`.

## High-level architecture

![LabLens application architecture](../assets/lablens-technical-architecture.webp)

The application is split into a browser-based frontend and a stateless API. The frontend owns the workspace state and visualizations. The API receives CSV data, validates and transforms it, runs the selected analysis, and returns JSON or a generated PDF.

## Components

### Frontend

- **React 18:** application components, workspace navigation, and local state.
- **Vite:** development server and production build.
- **Recharts:** interactive area, line, and bar charts.
- **lucide-react:** interface icons.
- **Browser file handling:** the selected CSV is held in browser memory and attached to each analysis request.

### Backend

- **FastAPI:** HTTP routes, multipart file handling, request validation, and JSON responses.
- **Pandas / NumPy:** CSV parsing, numeric and date cleaning, signed amount normalization, daily aggregation, and numerical operations.
- **scikit-learn:** Isolation Forest and Ridge regression.
- **Matplotlib:** static figures used in PDF exports.
- **ReportLab:** A4 PDF document layout, tables, typography, and image placement.

### Deployment

The optional `render-migration.yaml` defines two independent services:

- `lablens-api`: Python web service running Uvicorn.
- `lablens-frontend`: static site built from `frontend/`.

The frontend build receives `VITE_API_URL`. The API uses `FRONTEND_ORIGINS` for CORS configuration.

## Request lifecycle

1. The user selects a CSV and maps the date and monetary columns.
2. The browser posts the CSV and mapping values to a FastAPI endpoint as multipart form data.
3. The API parses the CSV, validates the selected columns, and normalizes monetary values into a common internal representation: `_date`, `_amount`, and `category`.
4. The selected analysis runs on the normalized data.
5. JSON results return to React and are rendered by Recharts and workspace tables.
6. For PDF export, the frontend posts the file and completed report-section settings to `/api/report`. Matplotlib creates static charts and ReportLab assembles the PDF.

## API responsibilities

| Endpoint | Responsibility | Output |
|---|---|---|
| `GET /health` | Service health | JSON status |
| `POST /api/inspect` | Detect date and numeric columns | Column candidates and date range |
| `POST /api/overview` | Financial totals and daily cash flow | JSON metrics and daily series |
| `POST /api/correlation` | Daily column association | Pearson/Spearman matrices and strongest pairs |
| `POST /api/anomalies` | Category-level unusual transaction detection | Review rows, category summary, timeline, methods |
| `POST /api/forecast` | Trend evaluation and future estimates | Forecast series, category series, holdout metrics |
| `POST /api/scenario` | Apply user-defined events to forecasts | Baseline/scenario totals and daily impact |
| `POST /api/report` | Re-run selected completed analyses and create a report | PDF stream |

## Internal data conventions

- `_date`: parsed transaction timestamp, with timezone information removed for the current MVP.
- `_amount`: normalized numeric amount. Signed values keep their sign; income mappings are positive; expense mappings are negative internally.
- `category`: source monetary column name, used to keep category-level results separate.
- Daily forecasting and correlation aggregate transactions by calendar day.
- Monetary values are displayed as USD in the current interface.

## State and persistence

The migration is intentionally stateless:

- No database or server-side transaction store.
- No user accounts or authentication.
- No bank API integration.
- The selected CSV remains in browser memory and is sent to the API for each analysis request.
- Analysis models are fitted at request time; model artifacts are not persisted.

This keeps the MVP small but means the user must re-upload or reselect the file after a browser reload.

## Source layout

```text
backend/main.py          FastAPI routes and PDF report generation
backend/requirements.txt Python API dependencies
frontend/src/App.jsx     React workspace and analysis flows
frontend/package.json    Frontend dependencies and Vite scripts
core/finance.py          Transaction preparation and Ridge forecasting
assets/                  README and architecture graphics
tests/test_api.py        API and report regression tests
render-migration.yaml   Optional two-service Render blueprint
MIGRATION.md             Local setup and deployment checklist
```
