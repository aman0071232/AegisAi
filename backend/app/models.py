
from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    JSON,
    Float,
)
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.database import Base


# =========================================================
# USER MODEL
# =========================================================

class User(Base):
    __tablename__ = "users"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    name = Column(
        String(100),
        nullable=False,
    )

    email = Column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )

    password_hash = Column(
        String(255),
        nullable=False,
    )

    is_active = Column(
        Integer,
        nullable=False,
        default=1,
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    datasets = relationship(
        "Dataset",
        back_populates="owner",
        cascade="all, delete-orphan",
    )


# =========================================================
# DATASET MODEL
# =========================================================

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    name = Column(
        String(255),
        nullable=False,
    )

    file_name = Column(
        String(255),
        nullable=False,
    )

    file_path = Column(
        String(500),
        nullable=False,
    )

    user_id = Column(
        Integer,
        ForeignKey(
            "users.id",
            ondelete="CASCADE",
        ),
        nullable=True,
        index=True,
    )

    owner = relationship(
        "User",
        back_populates="datasets",
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


# =========================================================
# MODEL RUN MODEL
# =========================================================

class ModelRun(Base):
    """
    Stores metadata for every machine-learning model
    trained by AegisAI.
    """

    __tablename__ = "model_runs"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    dataset_id = Column(
        Integer,
        ForeignKey(
            "datasets.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    model_id = Column(
        String(100),
        nullable=False,
        unique=True,
        index=True,
    )

    model_name = Column(
        String(100),
        nullable=False,
    )

    problem_type = Column(
        String(50),
        nullable=False,
    )

    target_column = Column(
        String(255),
        nullable=False,
    )

    metrics = Column(
        JSON,
        nullable=False,
        default=dict,
    )

    feature_importance = Column(
        JSON,
        nullable=False,
        default=list,
    )

    feature_audit = Column(
        JSON,
        nullable=False,
        default=dict,
    )

    model_path = Column(
        String(500),
        nullable=False,
    )

    training_rows = Column(
        Integer,
        nullable=False,
    )

    testing_rows = Column(
        Integer,
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )


# =========================================================
# MONITORING RUN MODEL
# =========================================================

class MonitoringRun(Base):
    """
    Stores historical model monitoring snapshots,
    including overall drift and feature-level results.
    """

    __tablename__ = "monitoring_runs"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    dataset_id = Column(
        Integer,
        ForeignKey(
            "datasets.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    model_id = Column(
        String(100),
        nullable=True,
        index=True,
    )

    model_name = Column(
        String(100),
        nullable=True,
    )

    target_column = Column(
        String(255),
        nullable=True,
    )

    overall_drift_score = Column(
        Float,
        nullable=True,
    )

    max_feature_drift = Column(
        Float,
        nullable=True,
    )

    features_checked = Column(
        Integer,
        nullable=False,
        default=0,
    )

    drifted_features = Column(
        Integer,
        nullable=False,
        default=0,
    )

    results = Column(
        JSON,
        nullable=False,
        default=dict,
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )


# =========================================================
# PENDING CLOUD STORAGE CLEANUP
# =========================================================

class StorageCleanup(Base):
    """Durable record of an object to delete after metadata commits."""

    __tablename__ = "storage_cleanup"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, nullable=False, index=True)
    # Intentionally no dataset FK: the cleanup must survive dataset deletion.
    dataset_id = Column(Integer, nullable=False)
    object_key = Column(String(500), nullable=False, unique=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
