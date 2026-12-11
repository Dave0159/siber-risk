from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from . import ml, scraper
from .database import Base, engine, get_db
from .features import build_features, explain
from .models import ExtractedFeatures, PageMetadata, Prediction, ScannedUrl

BASE_DIR = Path(__file__).resolve().parent
LABELS = ("aman", "mencurigakan", "phishing")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # shortcut: create_all instead of Alembic, switch when the schema starts changing in production
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="Deteksi Phishing Otomatis", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class ScanRequest(BaseModel):
    url: str


def _normalize(raw: str) -> str:
    url = (raw or "").strip()
    if not url:
        raise HTTPException(status_code=422, detail="URL wajib diisi")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.hostname or "." not in parsed.hostname:
        raise HTTPException(status_code=422, detail="URL tidak valid")
    return url


def _serialize(row: ScannedUrl) -> dict:
    meta = row.page_metadata
    features = row.features
    prediction = row.predictions[-1] if row.predictions else None
    return {
        "id": row.id,
        "url": row.url,
        "domain": row.domain,
        "submitted_at": row.submitted_at.isoformat(),
        "status": row.status,
        "label": prediction.label if prediction else None,
        "confidence": round(prediction.confidence_score, 4) if prediction else None,
        "model_version": prediction.model_version if prediction else None,
        "page_title": meta.page_title if meta else None,
        "domain_age_days": meta.domain_age_days if meta else None,
        "ssl_valid": meta.ssl_valid if meta else None,
        "redirect_count": meta.redirect_count if meta else None,
        "has_login_form": meta.has_login_form if meta else None,
        "features": features.feature_vector if features else None,
        "reasons": explain(features.feature_vector) if features else [],
    }


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/scan")
def scan(payload: ScanRequest, db: Session = Depends(get_db)):
    url = _normalize(payload.url)
    row = ScannedUrl(url=url, domain=urlparse(url).hostname, status="processing")
    db.add(row)
    db.commit()
    db.refresh(row)

    try:
        page = scraper.scrape(url)
    except Exception as exc:  # scraper is best-effort, never fail the scan
        page = {
            "reachable": False,
            "note": f"Scraping gagal ({type(exc).__name__}); hanya fitur URL yang dianalisis",
            "page_title": None,
            "ssl_valid": False,
            "redirect_count": 0,
            "has_login_form": False,
            "domain_age_days": -1,
            "raw_html_path": None,
        }

    features = build_features(url, page)
    try:
        label, confidence, probabilities, version = ml.predict(features)
    except ml.ModelNotReady as exc:
        row.status = "error"
        db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row.status = "done"
    row.page_metadata = PageMetadata(
        domain_age_days=page["domain_age_days"],
        ssl_valid=page["ssl_valid"],
        redirect_count=page["redirect_count"],
        has_login_form=page["has_login_form"],
        page_title=page["page_title"],
        raw_html_path=page["raw_html_path"],
    )
    row.features = ExtractedFeatures(
        url_length=features["url_length"],
        subdomain_count=features["subdomain_count"],
        suspicious_keyword_count=features["suspicious_keyword_count"],
        special_char_ratio=features["special_char_ratio"],
        feature_vector=features,
    )
    row.predictions.append(
        Prediction(
            model_version=version,
            label=label,
            confidence_score=confidence,
            predicted_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.refresh(row)

    result = _serialize(row)
    result.update(
        {
            "probabilities": {k: round(v, 4) for k, v in probabilities.items()},
            "reachable": page["reachable"],
            "note": page["note"],
        }
    )
    return result


@app.get("/history")
def history(
    limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)
):
    stmt = (
        select(ScannedUrl)
        .options(
            selectinload(ScannedUrl.page_metadata),
            selectinload(ScannedUrl.features),
            selectinload(ScannedUrl.predictions),
        )
        .order_by(ScannedUrl.submitted_at.desc(), ScannedUrl.id.desc())
        .limit(limit)
    )
    return [_serialize(row) for row in db.execute(stmt).scalars().all()]


@app.get("/stats")
def stats(days: int = Query(7, ge=1, le=90), db: Session = Depends(get_db)):
    start = datetime.now(timezone.utc) - timedelta(days=days - 1)
    start = start.replace(hour=0, minute=0, second=0, microsecond=0)

    stmt = (
        select(ScannedUrl)
        .options(selectinload(ScannedUrl.predictions))
        .where(ScannedUrl.submitted_at >= start)
    )
    buckets: dict[str, dict[str, int]] = {}
    for offset in range(days):
        day = (start + timedelta(days=offset)).date().isoformat()
        buckets[day] = {label: 0 for label in LABELS}

    for row in db.execute(stmt).scalars().all():
        if row.predictions:
            day = row.submitted_at.date().isoformat()
            if day in buckets:
                buckets[day][row.predictions[-1].label] += 1

    totals = {label: sum(day[label] for day in buckets.values()) for label in LABELS}
    return {
        "days": [{"date": day, **counts} for day, counts in buckets.items()],
        "totals": totals,
    }
