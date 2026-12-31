import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.auth import router as auth_router
from app.monitoring import router as monitoring_router
from app.performance import router as performance_router
from app.database import engine
from app.datasets import router as dataset_router
from app.dataset_manager import router as dataset_manager_router
from app.ml import router as ml_router
from app.decision import router as decision_router
from app.gemini import ask_gemini
from app.rate_limit import limiter


# =========================================================
# ENVIRONMENT CONFIGURATION
# =========================================================

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "AegisAI")
APP_ENV = os.getenv("APP_ENV", "development")


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title=f"{APP_NAME} API",
    description="Autonomous AI Data Intelligence Platform",
    version="1.0.0",
)


# =========================================================
# RATE LIMITING CONFIGURATION
# =========================================================

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)


# =========================================================
# CORS CONFIGURATION
# =========================================================

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Authorization",
        "Content-Type",
    ],
)


# =========================================================
# DATABASE CONFIGURATION
# =========================================================

# Database tables are managed through Alembic migrations.
# Do not use Base.metadata.create_all() here.


# =========================================================
# API ROUTERS
# =========================================================

app.include_router(dataset_router)
app.include_router(dataset_manager_router)
app.include_router(ml_router)
app.include_router(monitoring_router)
app.include_router(performance_router)
app.include_router(decision_router)
app.include_router(auth_router)


# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
def root():
    return {
        "name": APP_NAME,
        "status": "running",
        "message": "AegisAI backend is online",
        "environment": APP_ENV,
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


# =========================================================
# DEVELOPMENT-ONLY DIAGNOSTIC ENDPOINTS
# =========================================================

if APP_ENV.lower() == "development":

    @app.get("/db/test")
    def database_test():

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