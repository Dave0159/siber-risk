from fastapi.testclient import TestClient

from app.main import app


def fake_scrape(url: str) -> dict:
    return {
        "reachable": True,
        "note": None,
        "page_title": "Fake login page",
        "ssl_valid": False,
        "redirect_count": 3,
        "has_login_form": True,
        "domain_age_days": 9,
        "raw_html_path": None,
    }


def test_scan_history_and_stats(monkeypatch):
    monkeypatch.setattr("app.main.scraper.scrape", fake_scrape)
    with TestClient(app) as client:
        bad = client.post("/scan", json={"url": "bukan url"})
        assert bad.status_code == 422

        result = client.post(
            "/scan", json={"url": "http://paypal-verify-login.xyz/account"}
        )
        assert result.status_code == 200
        body = result.json()
        assert body["label"] in ("aman", "mencurigakan", "phishing")
        assert 0 <= body["confidence"] <= 1
        assert body["status"] == "done"
        assert body["has_login_form"] is True
        assert body["reasons"]

        history = client.get("/history").json()
        assert any(row["id"] == body["id"] for row in history)

        stats = client.get("/stats?days=7").json()
        assert len(stats["days"]) == 7
        assert sum(stats["totals"].values()) >= 1
