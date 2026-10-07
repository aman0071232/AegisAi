from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    JSON,
)
from sqlalchemy.sql import func

from app.database import Base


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

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ModelRun(Base):
    """
    Stores metadata for every machine-learning model
    trained by AegisAI.

    The actual sklearn model remains stored as a .joblib
    file inside the backend/models directory.

    PostgreSQL stores the searchable training metadata here.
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