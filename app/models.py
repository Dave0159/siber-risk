from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ScannedUrl(Base):
    __tablename__ = "scanned_urls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(Text)
    domain: Mapped[str] = mapped_column(String(255), index=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    status: Mapped[str] = mapped_column(String(20), default="queued")

    page_metadata: Mapped["PageMetadata | None"] = relationship(
        back_populates="scanned_url", cascade="all, delete-orphan", uselist=False
    )
    features: Mapped["ExtractedFeatures | None"] = relationship(
        back_populates="scanned_url", cascade="all, delete-orphan", uselist=False
    )
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="scanned_url", cascade="all, delete-orphan", order_by="Prediction.id"
    )


class PageMetadata(Base):
    __tablename__ = "page_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url_id: Mapped[int] = mapped_column(ForeignKey("scanned_urls.id"), unique=True)
    domain_age_days: Mapped[int | None] = mapped_column(Integer)
    ssl_valid: Mapped[bool] = mapped_column(Boolean, default=False)
    redirect_count: Mapped[int] = mapped_column(Integer, default=0)
    has_login_form: Mapped[bool] = mapped_column(Boolean, default=False)
    page_title: Mapped[str | None] = mapped_column(Text)
    raw_html_path: Mapped[str | None] = mapped_column(Text)

    scanned_url: Mapped[ScannedUrl] = relationship(back_populates="page_metadata")


class ExtractedFeatures(Base):
    __tablename__ = "extracted_features"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url_id: Mapped[int] = mapped_column(ForeignKey("scanned_urls.id"), unique=True)
    url_length: Mapped[int] = mapped_column(Integer)
    subdomain_count: Mapped[int] = mapped_column(Integer)
    suspicious_keyword_count: Mapped[int] = mapped_column(Integer)
    special_char_ratio: Mapped[float] = mapped_column(Float)
    feature_vector: Mapped[dict] = mapped_column(JSON)

    scanned_url: Mapped[ScannedUrl] = relationship(back_populates="features")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url_id: Mapped[int] = mapped_column(ForeignKey("scanned_urls.id"), index=True)
    model_version: Mapped[str] = mapped_column(String(50))
    label: Mapped[str] = mapped_column(String(20))
    confidence_score: Mapped[float] = mapped_column(Float)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    scanned_url: Mapped[ScannedUrl] = relationship(back_populates="predictions")


class User(Base):
    """Optional admin auth table. No auth endpoints are wired up yet."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(20), default="viewer")
