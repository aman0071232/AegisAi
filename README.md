<div align="center">

# AegisAI

### 🛡️ Autonomous AI Data Intelligence Platform

**From raw datasets to explainable predictions and informed decisions.**

<img src="https://readme-typing-svg.demolab.com?font=Space+Grotesk&weight=600&size=21&duration=3000&pause=1000&color=4B927D&center=true&vCenter=true&width=750&lines=Upload.+Understand.+Predict.+Decide.;AI-Powered+Data+Intelligence;Machine+Learning+%26+Explainable+AI;Your+Data.+Your+Workspace." alt="AegisAI: Upload, understand, predict, decide" />

[![Next.js](https://img.shields.io/badge/Next.js-16-171713?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-173B32?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)

[![Neon](https://img.shields.io/badge/Neon-PostgreSQL-00E599?style=flat-square&logo=postgresql&logoColor=white)](https://neon.tech/)
[![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Explainability](https://img.shields.io/badge/XAI-SHAP-173B32?style=flat-square)](https://shap.readthedocs.io/)
[![Gemini](https://img.shields.io/badge/AI-Google%20Gemini-8E75B2?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Storage](https://img.shields.io/badge/Storage-S3%20Compatible-2E7D65?style=flat-square)](#persistent-storage)
[![GitHub](https://img.shields.io/badge/GitHub-AegisAI-171713?style=flat-square&logo=github)](https://github.com/aman0071232/AegisAi)

[Overview](#overview) · [Features](#features) · [Architecture](#system-architecture) · [ML Lifecycle](#machine-learning-lifecycle) · [Setup](#getting-started) · [API](#api-reference) · [Roadmap](#roadmap)

</div>

---

## Overview

**AegisAI** is a full-stack data science and machine learning workspace that brings the analytical lifecycle into a single application. It helps users upload, inspect, clean, analyze and model tabular data, then explore predictions, ask AI-assisted questions and export reports.

It combines conventional statistical analysis and scikit-learn estimators with Google Gemini for natural-language interpretation. Predictions and SHAP explanations are grounded in the fitted machine learning pipeline; Gemini supports interpretation and decision assistance.

| 📊 Analyze | 🧠 Model | 🔍 Explain | 🎯 Decide |
| :--- | :--- | :--- | :--- |
| Profiling, EDA, quality, anomalies, forecasting | Classification and regression with a shared evaluation split | Feature audits, importance and SHAP | What-If simulation, AI Analyst, recommendations and PDF reports |

### Why AegisAI?

- **One workspace:** move between analysis, cleaning, model training and decision support.
- **Reusable data and models:** authenticated users can return to saved datasets and model runs.
- **Cloud persistence:** dataset files and model artifacts live in object storage, while records and ownership live in PostgreSQL.
- **Explainable ML:** compare model metrics, inspect features, and understand individual predictions.

## Features

| Module | Capabilities |
| :--- | :--- |
| 🔐 Authentication | Register, sign in, JWT bearer authentication, user-specific dataset ownership |
| 🗂️ My Workspace | List, search, rename, download, reopen and delete saved datasets |
| ☁️ Cloud storage | CSV/Excel uploads and trained model artifacts in S3-compatible object storage |
| 📋 Data profiling | Dataset shape, types, missing values, uniqueness, descriptive statistics |
| 🧹 Cleaning Studio | Preview and apply supported cleaning operations, save cleaned copies |
| 📊 Data exploration | Summary statistics, distributions, column analysis and correlations |
| 🚨 Anomaly detection | Identify and investigate unusual observations |
| 📈 Forecasting | Explore time-series projections |
| 🤖 AI Analyst | Ask natural-language questions using analytical context and Gemini |
| 🧠 Model Lab | Train and compare classification or regression models |
| ⚗️ What-If Simulator | Dataset-derived editable defaults, reference and alternative predictions |
| 🔍 Explainability | Feature audit, feature importance and SHAP-based explanations |
| 🏅 Model Registry & Compare | Saved model runs, metrics and side-by-side comparison |
| 🛡️ Model Governance | Review feature usage, exclusions and model-related information |
| 📡 Model Monitoring | Feature drift analysis and historical monitoring snapshots |
| 📉 Model Performance | Explore evaluation metrics and model diagnostic results |
| 🎯 Decision Intelligence | AI-assisted scenario interpretation and model-based decision support |
| 📄 Report Studio | Generate and download PDF analytical reports |
| 🔁 Storage cleanup | Confirmed deletion, associated model metadata removal and retryable cloud cleanup |

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Frontend | Next.js 16, React 19, TypeScript, CSS, Tailwind CSS |
| Visualization | Recharts, Lucide icons |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Data processing | Pandas, NumPy, SciPy |
| Machine learning | scikit-learn, joblib |
| Explainable AI | SHAP |
| Generative AI | Google Gemini API |
| Relational database | Neon PostgreSQL, SQLAlchemy, Psycopg 3 |
| Object storage | Neon S3-compatible storage, boto3, botocore |
| Auth & rate limiting | JWT (python-jose), Argon2, SlowAPI |
| Schema management | Alembic |
| Reports | ReportLab |
| Hosting | Render (API), Vercel (frontend) |
| Development | Git, GitHub, Swagger UI, npm, Python virtual environment |

---

## System Architecture

The platform separates presentation, analytical computation, relational metadata and persistent binary artifacts.

```mermaid
flowchart TB
    U["👤 User / Browser"] --> UI["Next.js · React · TypeScript"]
    UI -->|"HTTPS + JWT bearer token"| API["FastAPI REST API"]

    subgraph BACKEND["Application and analytics layer"]
      direction TB
      AUTH["Authentication and ownership checks"]
      DATA["Dataset management and cleaning"]
      ANALYTICS["Profiling · EDA · Anomaly detection · Forecasting"]
      ML["ML training · Prediction · SHAP"]
      INTEL["AI Analyst · Decision Intelligence · Reports"]
      CLEANUP["Retryable storage cleanup"]
      AUTH --> DATA
      AUTH --> ANALYTICS
      AUTH --> ML
      AUTH --> INTEL
      DATA --> CLEANUP
    end

    API --> AUTH
    DATA --> DB[("Neon PostgreSQL")]
    ML --> DB
    CLEANUP --> DB
    DATA --> OBJ[("Neon Object Storage")]
    ANALYTICS --> OBJ
    ML -->|"Datasets and joblib artifacts"| OBJ
    CLEANUP -->|"Delete queued objects"| OBJ
    INTEL -->|"Analytical context"| GEMINI["Google Gemini API"]
    INTEL -->|"Read authorized dataset / analysis"| OBJ

    classDef primary fill:#173b32,color:#fff,stroke:#173b32
    classDef storage fill:#e6f5ce,color:#173b32,stroke:#68865b
    classDef service fill:#eaf0ec,color:#173b32,stroke:#79958a
    class UI,API primary
    class DB,OBJ storage
    class AUTH,DATA,ANALYTICS,ML,INTEL,CLEANUP,GEMINI service
```

### Deployment topology

```mermaid
flowchart LR
    Browser["Browser"] -->|"HTTPS"| Vercel["Vercel: Next.js"]
    Vercel -->|"API requests from client"| Render["Render: FastAPI"]
    Render -->|"SQL over TLS"| Neon["Neon PostgreSQL"]
    Render -->|"S3-compatible API"| Storage["Neon Object Storage"]
    Render -->|"Server-side API calls"| Gemini["Gemini"]
    GitHub["GitHub repository"] -.->|"Frontend deployment"| Vercel
    GitHub -.->|"Backend deployment"| Render
```

The API is configured for deployment at [aegisai-api-mkzo.onrender.com](https://aegisai-api-mkzo.onrender.com). Verify the current deployment and configure the frontend origin and API URL before public use.

## Data Intelligence Workflow

```mermaid
flowchart TD
    A["Sign in / Register"] --> B["Upload CSV or Excel"]
    B --> C["Validate file and store dataset"]
    C --> D["Profile and assess data quality"]
    D --> E{"Clean data?"}
    E -->|"Yes"| F["Preview cleaning"]
    F --> G["Save cleaned dataset"]
    E -->|"Continue"| H["Explore dataset"]
    G --> H
    H --> I["EDA / Correlations / Anomalies / Forecasting"]
    H --> J["AI Analyst"]
    H --> K["Model Lab"]
    K --> L["Compare evaluated models"]
    L --> M["Explain and simulate"]
    M --> N["Decision Intelligence"]
    I --> O["Report Studio"]
    J --> O
    N --> O
    O --> P["Download PDF report"]
```

## Machine Learning Lifecycle

AegisAI trains multiple estimators for a selected target and compares them using a common holdout split.

| Problem | Estimators | Example evaluation metrics |
| :--- | :--- | :--- |
| Classification | Logistic Regression, Random Forest, Extra Trees | Accuracy, precision, recall, F1 |
| Regression | Ridge Regression, Random Forest, Extra Trees | MAE, RMSE, R² |

```mermaid
flowchart TD
    D["Authorized dataset"] --> T["Select target"]
    T --> A["Feature audit and preprocessing"]
    A --> S["Common train / test split"]
    S --> C{"Problem type"}
    C -->|"Classification"| CL["Logistic Regression · Random Forest · Extra Trees"]
    C -->|"Regression"| RG["Ridge · Random Forest · Extra Trees"]
    CL --> E["Evaluate on held-out test data"]
    RG --> E
    E --> R["Compare metrics and register models"]
    R --> DB[("PostgreSQL: run metadata")]
    R --> OS[("Object Storage: fitted pipelines")]
    OS --> P["Load selected pipeline"]
    P --> X["SHAP explanations and What-If predictions"]
    P --> M["Performance and feature drift monitoring"]
    M --> H[("Monitoring history")]
    X --> DEC["Decision Intelligence"]
```

### What-If and explainability

- Numeric and date defaults use observed middle values; categorical defaults use common observed categories.
- The simulator restricts inputs to features accepted by the training audit.
- Each scenario is passed through the saved preprocessing and estimator pipeline.
- Baseline and alternative predictions can be compared with model-based explanations.
- Decision narratives assist interpretation; scenario results are conditional predictions, not proof of causality.

## Persistent Storage

AegisAI stores structured application data separately from file contents.

| PostgreSQL | S3-compatible object storage |
| :--- | :--- |
| Users and dataset ownership | Original CSV/Excel files |
| Dataset names and object keys | Cleaned dataset copies |
| Model run metrics and artifact references | Serialized joblib model pipelines |
| Monitoring snapshots and cleanup queue | Objects pending cleanup until deletion succeeds |

Illustrative object keys:

```text
users/{user_id}/{file_uuid}.csv
users/{user_id}/{file_uuid}.xlsx
models/users/{user_id}/datasets/{dataset_id}/{model_uuid}.joblib
```

The backend can process cloud files in memory or use scoped temporary files where an existing processing component requires a local path. New dataset and model artifacts do not depend on the hosting instance's persistent disk.

### Database relationships

```mermaid
erDiagram
    USERS ||--o{ DATASETS : owns
    DATASETS ||--o{ MODEL_RUNS : trains
    DATASETS ||--o{ MONITORING_RUNS : records
    USERS ||--o{ STORAGE_CLEANUP : requests

    USERS {
        int id PK
        string name
        string email
        string password_hash
        datetime created_at
    }
    DATASETS {
        int id PK
        int user_id FK
        string name
        string file_name
        string file_path
        datetime created_at
    }
    MODEL_RUNS {
        int id PK
        int dataset_id FK
        string model_id
        string model_name
        string target_column
        json metrics
        string model_path
        datetime created_at
    }
    MONITORING_RUNS {
        int id PK
        int dataset_id FK
        string model_id
        float overall_drift_score
        json results
        datetime created_at
    }
    STORAGE_CLEANUP {
        int id PK
        int user_id
        int dataset_id
        string object_key
    }
```

The ER diagram shows logical ownership and relationships. The cleanup queue intentionally retains the dataset identifier after its dataset record is deleted; its user and dataset identifiers are stored without foreign-key constraints.

### Reliable deletion

```mermaid
sequenceDiagram
    actor User
    participant UI as My Workspace
    participant API as Dataset Manager
    participant DB as PostgreSQL
    participant S3 as Object Storage
    User->>UI: Confirm permanent deletion
    UI->>API: DELETE dataset with confirmation
    API->>DB: Verify ownership and gather object keys
    API->>DB: Delete related metadata and enqueue cleanup in one transaction
    DB-->>API: Commit
    API->>S3: Delete queued objects
    alt Storage deletion succeeds
        API->>DB: Remove completed cleanup obligations
        API-->>UI: Dataset removed, cleanup complete
    else Storage deletion fails
        API-->>UI: Dataset removed, cleanup pending
        User->>UI: Retry cleanup
        UI->>API: POST cleanup retry
    end
```

Legacy local files and standalone report or conversation files are retained by the current deletion workflow.

## Repository Structure

Selected implementation files and routes:

```text
AegisAI/
├── frontend/
│   ├── app/
│   │   ├── page.tsx
│   │   ├── login/
│   │   ├── register/
│   │   └── workspace/
│   │       ├── datasets/
│   │       ├── clean/
│   │       ├── explore/
│   │       ├── anomalies/
│   │       ├── forecast/
│   │       ├── analyst/
│   │       ├── intelligence/
│   │       ├── ml/
│   │       ├── model-compare/
│   │       ├── model-registry/
│   │       ├── model-governance/
│   │       ├── model-monitoring/
│   │       ├── model-performance/
│   │       ├── explainability/
│   │       ├── decision/
│   │       └── report/
│   ├── lib/
│   │   ├── api.ts
│   │   └── auth.ts
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── database.py
│   │   ├── models.py
│   │   ├── auth.py
│   │   ├── datasets.py
│   │   ├── dataset_manager.py
│   │   ├── dataset_storage.py
│   │   ├── storage.py
│   │   ├── model_storage.py
│   │   ├── profiler.py
│   │   ├── cleaning.py
│   │   ├── ml.py
│   │   ├── ml_engine.py
│   │   ├── shap_engine.py
│   │   ├── monitoring.py
│   │   ├── performance.py
│   │   ├── decision.py
│   │   ├── gemini.py
│   │   └── rate_limit.py
│   ├── alembic/
│   │   └── versions/
│   ├── alembic.ini
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.13 (the version used in the local development environment)
- Node.js and npm, compatible with the pinned Next.js version
- PostgreSQL database in Neon
- Private S3-compatible object storage bucket and credentials
- Google Gemini API key

### 1. Clone and initialize

```bash
git clone https://github.com/aman0071232/AegisAi.git
cd AegisAi
cd backend
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install the backend dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Backend configuration

Create `backend/.env` using **your own** database, Gemini and storage credentials.

```dotenv
APP_NAME=AegisAI
APP_ENV=development
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@NEON_HOST/DB?sslmode=require
JWT_SECRET_KEY=REPLACE_WITH_A_STRONG_RANDOM_SECRET
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

NEON_STORAGE_BUCKET=aegisai-datasets
AWS_ENDPOINT_URL_S3=YOUR_S3_COMPATIBLE_ENDPOINT
AWS_REGION=YOUR_STORAGE_REGION
AWS_ACCESS_KEY_ID=YOUR_STORAGE_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_STORAGE_SECRET_KEY
```

Create a strong JWT secret locally (never publish the output):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

| Variable | Purpose |
| :--- | :--- |
| `DATABASE_URL` | SQLAlchemy connection to PostgreSQL |
| `JWT_SECRET_KEY` | Signing and validating JWTs |
| `GEMINI_API_KEY` | Server-side Gemini requests |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins |
| `APP_ENV` | Development or production configuration |
| `NEON_STORAGE_BUCKET` | Bucket containing private dataset and model artifacts |
| `AWS_ENDPOINT_URL_S3` | S3-compatible object storage endpoint |
| `AWS_REGION` | Storage region |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Backend-only object storage credentials |

Use the storage provider's actual endpoint and region. Never put storage credentials or the Gemini secret in the frontend.

### 3. Initialize the schema and run the API

From `backend/`:

```bash
alembic upgrade head
python -m uvicorn app.main:app --reload
```

| Endpoint | Local URL |
| :--- | :--- |
| API root | http://127.0.0.1:8000 |
| Health check | http://127.0.0.1:8000/health |
| Swagger UI | http://127.0.0.1:8000/docs |
| OpenAPI schema | http://127.0.0.1:8000/openapi.json |

### 4. Start the frontend

Open another terminal from the project root:

```bash
cd frontend
npm ci
```

Create `frontend/.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

```bash
npm run dev
```

Visit **http://localhost:3000**, register an account and upload a sample dataset.

## API Reference

All dataset and model IDs refer to records in the workspace. Protected requests require an access token in the `Authorization: Bearer <token>` header.

### Authentication and dataset management

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| POST | `/auth/register` | Create user account |
| POST | `/auth/login` | Obtain access token |
| GET | `/auth/me` | Current user |
| POST | `/datasets/upload` | Upload supported dataset |
| GET | `/datasets` | List owned datasets |
| PATCH | `/datasets/{id}/name` | Rename dataset |
| GET | `/datasets/{id}/download` | Download dataset |
| DELETE | `/datasets/{id}?confirm=true` | Confirmed permanent deletion |
| POST | `/datasets/cleanup/retry` | Retry queued object cleanup |

### Analysis and intelligence

| Method | Endpoint |
| :--- | :--- |
| GET | `/datasets/{id}/profile` |
| GET | `/datasets/{id}/quality` |
| GET | `/datasets/{id}/eda` |
| GET | `/datasets/{id}/anomalies` |
| GET | `/datasets/{id}/analytics/summary` |
| POST | `/datasets/{id}/analytics/correlation` |
| POST | `/datasets/{id}/clean/preview` |
| POST | `/datasets/{id}/clean/apply` |
| POST | `/datasets/{id}/forecast` |
| POST | `/datasets/{id}/agent` |
| POST | `/datasets/{id}/decision/parse` |
| GET | `/datasets/{id}/report/download` |

### ML and monitoring

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/datasets/{id}/ml/info` | Training metadata and simulator defaults |
| POST | `/datasets/{id}/ml/train` | Train and evaluate models |
| GET | `/datasets/{id}/ml/history` | Saved model runs |
| POST | `/datasets/{id}/ml/predict` | Run selected model |
| POST | `/datasets/{id}/ml/predict/explain` | Prediction and explanation |
| GET | `/datasets/{id}/ml/shap` | Model explanation |
| GET | `/datasets/{id}/ml/performance` | Performance diagnostics |
| GET | `/datasets/{id}/ml/monitoring` | Monitoring analysis |
| POST | `/datasets/{id}/ml/monitoring/run` | Store monitoring snapshot |
| GET | `/datasets/{id}/ml/monitoring/history` | Monitoring history |

For exact request schemas, query parameters and response models, use Swagger UI.

## Deployment

### Backend · Render

Use the `backend` directory as the service root.

```bash
# Build command
python -m pip install -r requirements.txt

# Start command
python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

Set backend configuration variables in the service environment, use `APP_ENV=production` and set `CORS_ORIGINS` to the actual trusted frontend URL. Run `alembic upgrade head` once against the intended production database before serving the new version. Avoid concurrent migration execution across instances.

### Frontend · Vercel

- Use the `frontend` directory as the project root.
- Set `NEXT_PUBLIC_API_URL` to the deployed HTTPS backend URL.
- Build and deploy using the Next.js framework preset.
- Check the API URL, auth flow, dataset uploads and model loading after deployment.

**Deployment status:** the updated source and local production build have been verified. Current live deployment and end-to-end cloud availability depend on the hosting configuration.

## Verification and Testing

```bash
# Frontend
cd frontend
npm run build
```

```bash
# Backend (from backend/)
python -m compileall -q app
alembic current
alembic heads
python -m pip check
```

| Check | Expected local result |
| :--- | :--- |
| Next.js build | All application routes compile and prerender |
| Python compilation | No syntax errors |
| Alembic | Current revision matches the migration head |
| Package consistency | No broken requirements |
| Data lifecycle | Upload, reopen, clean, rename, download and delete |
| ML lifecycle | Train, compare, predict, explain and reload saved artifacts |
| User isolation | A second account cannot access the first account's owned records |
| Persistence | Cloud datasets and saved models remain accessible after a backend restart |
| Reports | PDF generation and download |

Local functional testing and production build checks have been completed by the project developer. An automated end-to-end test suite and independent security audit are future improvements.

## Security and Design Considerations

- Argon2 password hashing and JWT-based authentication.
- User-specific dataset access checks and cloud object key namespaces.
- Login and registration rate limits through SlowAPI.
- Explicit CORS allowlist, server-only keys and environment-based configuration.
- Upload format validation and size checks.
- Confirmation before destructive deletion, with a database-backed cleanup queue.
- Training and artifact uploads occur outside the long-lived database transaction; run records are saved in a fresh transaction.
- Only trusted server-generated model artifacts should be deserialized with joblib.
- Never commit private datasets, model binaries, credentials or environment files.
- Gemini requests can include dataset-derived analytical context. Use appropriate data-handling policies for sensitive uploads.

## Roadmap

- [x] Dataset profiling, cleaning, EDA and anomaly detection
- [x] Authentication and dataset ownership
- [x] AI Analyst and PDF reports
- [x] Classification, regression, model comparison and registry
- [x] SHAP, What-If simulation, monitoring and performance dashboards
- [x] Forecasting and decision intelligence
- [x] Cloud dataset and model persistence
- [x] Dataset management with retryable cloud cleanup
- [ ] Background training and job progress updates
- [ ] Dataset version history and lineage
- [ ] Storage quotas and usage dashboards
- [ ] Automated integration tests and CI/CD
- [ ] Collaborative workspaces and role-based access
- [ ] Production observability and load testing

---

## Author

<div align="center">

### 👨‍💻 Aman Gupta

**B.Tech · Data Science | Full-Stack Development · Machine Learning**

[![GitHub](https://img.shields.io/badge/GitHub-aman0071232-171713?style=for-the-badge&logo=github)](https://github.com/aman0071232)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Aman%20Gupta-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/aman-gupta-2b9625327/)
[![Portfolio](https://img.shields.io/badge/Portfolio-View%20Projects-173B32?style=for-the-badge&logo=vercel)](https://portfolio-eight-inky-26.vercel.app/)

**If you find AegisAI useful, consider giving the repository a ⭐.**

*Built to make data intelligence accessible, explainable and actionable.*

[⬆ Back to top](#aegisai)

</div>
