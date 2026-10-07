from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.monitoring import router as monitoring_router
from app.performance import router as performance_router
from app.database import engine
from app.datasets import router as dataset_router
from app.ml import router as ml_router
from app.gemini import ask_gemini


app = FastAPI(
    title="AegisAI API",
    description="Autonomous AI Data Intelligence Platform",
    version="1.0.0",
)


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Database
# ---------------------------------------------------------

# Tables are managed by Alembic migrations.
# Do not use Base.metadata.create_all() here.


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------

app.include_router(dataset_router)
app.include_router(ml_router)
app.include_router(monitoring_router)
app.include_router(performance_router)


# ---------------------------------------------------------
# Basic endpoints
# ---------------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "AegisAI",
        "status": "running",
        "message": "AegisAI backend is online",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


@app.get("/db/test")
def database_test():
    from sqlalchemy import text

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT 1")
        ).scalar()

    return {
        "database": "PostgreSQL",
        "status": "connected",
        "result": result,
    }


@app.get("/ai/test")
def ai_test():
    response = ask_gemini(
        "Say hello in one short sentence as AegisAI."
    )

    return {
        "model": "gemini-3.6-flash",
        "response": response,
    }