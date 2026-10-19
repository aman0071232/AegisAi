# AegisAI — AI-Powered Data Intelligence Platform

AegisAI is an AI-powered data analytics platform designed to help users transform raw datasets into meaningful insights. It combines data profiling, data-quality analysis, exploratory data analysis (EDA), anomaly detection, natural-language data questions, and AI-generated recommendations in one workspace.

The platform uses a **Next.js frontend, FastAPI backend, PostgreSQL database, Pandas for data analysis, and Google Gemini for AI-powered insights**.

## ✨ Features

- **Dataset Upload:** Upload CSV and Excel (`.csv`, `.xlsx`) datasets for analysis.
- **Automated Data Profiling:** Explore dataset structure, columns, data types, and statistical summaries.
- **Data Quality Analysis:** Identify missing values and other potential data-quality issues.
- **Exploratory Data Analysis (EDA):** Analyze distributions, summary statistics, and relationships between variables.
- **Anomaly Detection:** Help identify unusual values and patterns in datasets.
- **AI-Powered Insights:** Generate contextual insights and recommendations using Google Gemini.
- **Natural-Language Data Questions:** Ask questions about uploaded datasets in plain English.
- **Column Analysis:** Examine individual columns to understand their characteristics and distributions.
- **Correlation Analysis:** Investigate relationships between numerical variables.
- **Decision Center:** Review analytical recommendations to support data-driven decisions.
- **Report Studio:** Generate and download PDF analytical reports.
- **Database Integration:** Store application data in PostgreSQL using SQLAlchemy.
- **Database Migrations:** Manage schema changes using Alembic.
- **API Documentation:** Explore and test backend endpoints through FastAPI's Swagger UI.

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Backend | Python, FastAPI |
| Data Analysis | Pandas, NumPy |
| AI Integration | Google Gemini API |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Database Migrations | Alembic |
| Database Driver | Psycopg 3 |
| API Testing | Swagger UI, Postman |
| Version Control | Git, GitHub |

## 🏗️ Architecture

```text
                 ┌─────────────────────────┐
                 │       Next.js UI        │
                 │ Analytics Workspace    │
                 └────────────┬────────────┘
                              │ HTTP / REST API
                 ┌────────────▼────────────┐
                 │      FastAPI Backend    │
                 │                         │
                 │ Dataset Processing      │
                 │ Data Quality & EDA      │
                 │ Anomaly Detection       │
                 │ AI Insights             │
                 │ Report Generation       │
                 └──────┬──────────┬───────┘
                        │          │
               ┌────────▼─────┐  ┌─▼────────────────┐
               │ PostgreSQL   │  │ Google Gemini API│
               │ SQLAlchemy   │  │ AI-Powered       │
               │ & Alembic    │  │ Insights         │
               └──────────────┘  └──────────────────┘
```

## 📂 Project Structure

The following is a high-level representation. Adjust filenames and folders to match your actual repository.

```text
AegisAI/
├── frontend/
│   ├── app/
│   ├── components/
│   ├── public/
│   ├── package.json
│   └── ...
│
└── backend/
    ├── app/
    │   ├── main.py
    │   └── ...
    ├── alembic/
    ├── uploads/
    ├── alembic.ini
    ├── requirements.txt
    └── .env
```

## ⚙️ Getting Started

### Prerequisites

Install or configure the following:

- Python 3.11 or a compatible Python version for your dependencies
- Node.js and npm
- PostgreSQL
- A Google Gemini API key

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AegisAI
```

Replace the placeholder with your actual repository URL.

### 2. Set Up the Backend

Open a terminal in the backend directory:

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file inside `backend/` and add the configuration values your application requires:

```env
DATABASE_URL=postgresql+psycopg://YOUR_USER:YOUR_PASSWORD@localhost:5432/aegisai
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Replace the placeholders with your local PostgreSQL credentials and Gemini API key. Add any other environment variables required by your implementation.

**Security:** Never commit `.env` files, database passwords, API keys, or other secrets to GitHub. Add `.env` and other sensitive configuration files to `.gitignore`.

### 4. Create the Database

Create a PostgreSQL database named `aegisai` if it does not already exist.

Using `psql`:

```sql
CREATE DATABASE aegisai;
```

Run the database migrations from the backend directory:

```bash
alembic upgrade head
```

### 5. Start the Backend

From `backend/`, run:

```bash
python -m uvicorn app.main:app --reload --reload-dir app
```

The backend should start on:

```text
http://127.0.0.1:8000
```

Open the interactive API documentation at:

**http://127.0.0.1:8000/docs**

You can also check the application's health endpoint at:

**http://127.0.0.1:8000/health**

### 6. Start the Frontend

Open a second terminal and navigate to the frontend directory:

```bash
cd frontend
npm install
```

Configure the frontend API base URL according to your application's environment-variable naming convention and the backend address.

Start the development server:

```bash
npm run dev
```

Open the local URL printed by Next.js in your terminal, typically:

**http://localhost:3000**

> Note: The exact environment-variable names, database migration configuration, and available scripts depend on your repository's current implementation.

## 🔄 How It Works

1. **Upload:** The user uploads a supported dataset.
2. **Profile:** AegisAI examines the dataset's structure, data types, and summary statistics.
3. **Analyze:** Data-processing components perform quality checks, exploratory analysis, correlation analysis, and anomaly detection.
4. **Generate Insights:** Gemini AI helps turn analytical results into understandable explanations and recommendations.
5. **Explore:** Users interact with the dataset through analytical views and natural-language questions.
6. **Make Decisions:** The Decision Center presents recommendations based on the available analysis.
7. **Export:** The Report Studio generates a downloadable PDF report.

## 🔌 API

AegisAI uses FastAPI to expose backend functionality.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check backend health |
| `GET /docs` | Open interactive Swagger API documentation |
| `POST /datasets/upload` | Upload a supported dataset, where configured |

The exact request parameters, response schemas, and additional endpoints can be explored through Swagger UI after starting the backend.

## 🧪 Testing

Recommended checks when running the project locally:

- Verify that the backend health endpoint responds successfully.
- Confirm the database connection and migrations.
- Upload a valid CSV or Excel dataset.
- Test profiling, data-quality analysis, and EDA.
- Verify AI-generated insights with a working Gemini API key.
- Check the Decision Center recommendations.
- Generate and open a PDF report.
- Test error handling for invalid files and missing configuration.

## 🔐 Security Considerations

- Store API keys and database credentials in environment variables.
- Never expose the Gemini API key in frontend code.
- Validate uploaded files and handle malformed datasets safely.
- Configure CORS for trusted frontend origins.
- Use parameterized database operations through the ORM.
- Apply suitable authentication and authorization wherever protected functionality is exposed.
- Avoid committing uploaded datasets containing sensitive or personally identifiable information.

## 🚀 Future Improvements

Potential extensions for AegisAI include:

- Automated data-cleaning workflows.
- Interactive visualizations and advanced analytics.
- More sophisticated anomaly-detection methods.
- Additional AI-assisted analytical workflows.
- Scheduled reports and reusable analysis templates.
- Background processing for large datasets.
- Role-based access control and collaborative workspaces.
- Production deployment, monitoring, and scalable storage.

These are potential enhancements, not a claim that every item is already implemented.

## 🎯 Project Goal

AegisAI aims to make data analysis more accessible by combining conventional analytical techniques with AI-assisted interpretation, helping users move from raw data to understandable insights and actionable recommendations.

## 👨‍💻 Author

**Aman Gupta**

- GitHub: [aman0071232](https://github.com/aman0071232)
- LinkedIn: [Aman Gupta](https://www.linkedin.com/in/aman-gupta-2b9625327/)
- Portfolio: [View Portfolio](https://portfolio-eight-inky-26.vercel.app/)

---

*Built with Python, FastAPI, Next.js, PostgreSQL, and Google Gemini AI.*

