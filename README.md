# Autonomous Data Intelligence Platform

A full-stack analytics platform that works like a data analyst, statistician and ML engineer. You can upload data or connect a database, ask questions in plain language, or state an objective and let a team of agents plan, run, check and report the analysis.

Every number shown in the platform comes from code that actually ran (pandas, SciPy, statsmodels, scikit-learn, XGBoost, SHAP, LIME). The LLM only plans the work and writes the explanations. The platform checks each figure an LLM narrative quotes against the computed results.

## Quick start (Windows, no infrastructure required)

```powershell
# Backend
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# Frontend (second terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 and create an account. **The first account becomes the administrator.** Then open **Data Workspace** and load a sample dataset. `start.ps1` starts both servers. API docs are at http://localhost:8000/docs.

macOS/Linux: same steps, but use `.venv/bin/python`.

### Defaults and production options

| Concern | Default (zero setup) | Production option |
|---|---|---|
| Metadata DB | SQLite at `backend/data/platform.db` | PostgreSQL via `DATABASE_URL` |
| Background jobs | In-process thread pool | Celery + Redis via `REDIS_URL`; run `celery -A app.jobs.celery_app worker` (add `-P solo` on Windows) |
| Experiment tracking | Models stored as joblib files with full metadata in the DB | MLflow via `MLFLOW_TRACKING_URI` |
| LLM | Built-in deterministic planner | OpenAI (or any compatible API) or local Ollama; set in **Settings** or `.env` |

`docker-compose.yml` starts Postgres, Redis and MLflow. Copy `backend/.env.example` to `backend/.env`, and **set `SECRET_KEY` before sharing a deployment**.

## Modules

| Area | What it does |
|---|---|
| **Overview** | Counts, recent datasets, models and analyses, monitoring alerts, pending approvals |
| **Autonomous Analyst** | Classifies the objective, plans a dependency-ordered agent workflow, executes and validates it, then writes a report |
| **Data Workspace** | Upload CSV/TSV/XLSX/XLS/JSON/JSONL/Parquet (Polars for large CSVs), sample data, REST API import, merge/append, version history, sharing, download |
| **Dataset Explorer** | Paged, sortable, searchable grid; schema with semantic types; per-column profiling; chart builder |
| **Cleaning Studio** | Detects missing values, duplicates, wrong types, invalid values, outliers, inconsistent formatting and categories, and probable typos. Plans are editable (16 operations) and previewed before/after. Each run creates a **new version that stays pending until you approve it** |
| **EDA** | Mean/median/mode, variance/SD, quantiles, skew/kurtosis, frequencies, Pearson/Spearman matrices, histograms+KDE, box, scatter+OLS, bar, line, heatmap, pair plots. Detects group differences, trends and Isolation-Forest anomalies, with a written explanation for each finding |
| **Statistical Analysis** | Test advisor plus t-tests, Mann–Whitney, ANOVA (+Tukey), Kruskal–Wallis, χ² (+Fisher), correlation, OLS/logistic regression (VIF, Breusch–Pagan, Durbin–Watson), CIs (t, bootstrap, Wilson), normality and distribution fitting, Bayesian estimation, A/B testing, sampling. Results include assumption checks and effect sizes |
| **AI Data Analyst** | Natural language → Python/SQL/validated tool → sandboxed execution with self-repair → grounded narrative with number verification. Keeps conversation memory; code can be edited and re-run |
| **Insights** | Period-over-period change detection, segment decomposition (root cause), drivers with confounding warnings, anomalous periods. Recommendations cite the insight that supports them |
| **ML Studio** | Task detection, target suggestion, leakage guard, time-aware or stratified validation, CV comparison of Logistic/Ridge, Decision Tree, Random Forest, HistGradientBoosting, XGBoost and SVM, randomized tuning, holdout metrics (accuracy/precision/recall/F1/ROC-AUC/confusion matrix; MAE/MSE/RMSE/R²/MAPE), permutation importance. Clustering with K-means (k chosen by silhouette), DBSCAN and PCA |
| **Prediction & Forecast** | Backtested Holt-Winters/SARIMA forecasts vs a naive baseline with prediction intervals. Batch and single predictions (split-conformal intervals for regression). Anomaly/fraud scoring with reasons. Use-case guides (churn, CLV, segmentation, demand) |
| **Explainable AI** | Global SHAP (bar + beeswarm), local SHAP or LIME aggregated back to original columns, group-fairness audit (disparate impact) |
| **What-If Simulator** | Multi-scenario simulations (%, add, multiply, set, optional segment filter) and sensitivity curves. Results are labelled SIMULATED, list assumptions, and warn when values fall outside the training range |
| **Model Monitoring** | PSI/KS feature drift, prediction drift, performance decay when labels exist, retraining recommendation, data-quality regression between versions, history |
| **Reports** | Executive summary, overview, quality, statistics, EDA, correlations, ML, forecasts, explanations, insights, recommendations, limitations. Export to **PDF, PowerPoint, Excel, CSV** |
| **Connections** | PostgreSQL, MySQL, MongoDB, SQLite, REST. Credentials are Fernet-encrypted; SQL is restricted to read-only queries |
| **History** | Every analysis is persisted with its parameters, dataset version and full result |
| **Settings** | LLM provider and keys (encrypted, masked), users and roles, audit log, backups |

## Architecture

```
frontend/  Next.js 16 + TypeScript + Tailwind 4 + Plotly
backend/app/
  main.py            FastAPI app, error handling
  api/               auth, datasets (+cleaning, connections), analysis, ml, chat, system
  services/          ingestion, cleaning, eda, statistics, automl, predictive, explain,
                     insights, whatif, monitoring, reporting, nlq, llm, sandbox, charts
  agents/            10 agents + orchestrator (planning, dependencies, shared context)
  jobs.py            background jobs (thread pool or Celery), progress persisted in DB
  security.py        JWT auth, RBAC (admin/analyst/viewer), Fernet encryption, audit log
  storage.py         immutable Parquet dataset versions, access control
```

**Agents:** Data Understanding → Data Cleaning → Data Analyst → Statistical → Machine Learning → Predictive → Explainability → Insights → Validation → Reporting. The orchestrator picks a workflow from the objective (full, prediction, forecast, segmentation, root cause) and skips agents whose dependencies failed. The Validation agent independently recomputes key figures and checks several things: p-value bounds, assumption violations, whether models beat their baselines, suspiciously perfect scores (possible leakage), whether CV and holdout scores agree, forecast skill and interval ordering, and that every recommendation cites evidence.

**Sandbox:** generated Python is AST-validated before it runs:
- only allow-listed imports
- no `open`, `exec` or `eval`
- no dunder access
- no file I/O methods

It then runs in a separate single-use process with:
- sockets disabled
- a wall-clock timeout
- a memory cap (Windows Job Object or POSIX rlimit)
- a scrubbed environment

Each worker is spawned in advance so imports are already loaded when a job arrives. SQL runs against a query-only in-memory SQLite copy, with a time limit.

## Security notes

- Passwords are hashed with bcrypt. JWTs expire after 12 h.
- Roles: `admin` has full access and can manage users, the audit log and backups. `analyst` can create and modify their own data and models. `viewer` can read and analyse only.
- Owners share datasets read-only with other users, by email.
- Destructive actions (dataset/model deletion) need explicit confirmation, and the API enforces it. Cleaning never changes the current version without approval.
- Audit log covers logins, imports, downloads, deletions, sandbox runs, exports and settings changes.
- Backups (admin) zip the SQLite DB (online backup API) plus all dataset, model and report files. With PostgreSQL, also use `pg_dump`.

## Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest tests -q
```

The 23 tests cover:
- service correctness against SciPy/pandas
- sandbox blocking and limits
- number verification and column matching
- an end-to-end API workflow: upload → cleaning approval → EDA/stats/insights → chat → AutoML → SHAP/LIME/bias → what-if → monitoring → forecasting → reports in all four formats → autonomous agents → RBAC isolation → secret masking → backup

## Limitations

- Without an LLM, the AI analyst uses a deterministic intent parser. It covers rankings, comparisons, trends, aggregates, distributions, segments, correlations, anomalies, forecasts and why-questions, but not arbitrary phrasing. Configure OpenAI or Ollama for open-ended questions.
- Deep-learning models (PyTorch/TensorFlow) are not included; the AutoML candidates are classical and gradient-boosting models. These usually lead on tabular data, and leaving out torch keeps the install light.
- The sandbox is strong process-level isolation, not a container or VM. For hostile multi-tenant use, run the backend in a container.
- AutoML samples to 200k rows and clustering to 50k for responsiveness.
