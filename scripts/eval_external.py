"""Evaluate the saved model on URLs outside the training dataset.

Phishing: current OpenPhish public feed (https://openphish.com/feed.txt).
Legit:    Tranco top-1M list, top domains, one https:// URL per domain.
          Domains that appear in the training CSV are removed.

Each URL goes through the same page scraper as /scan, so redirects and
password forms are real. Domain age comes from RDAP instead of WHOIS here:
RDAP is one HTTPS call per domain and can handle hundreds of lookups.
WHOIS would timeout or rate-limit the run. A failed lookup stays -1, the
same "unknown" value the app uses.

Results go to models/external_eval.json.

Usage: python scripts/eval_external.py [--limit 150] [--workers 16]
"""

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from app import scraper  # noqa: E402
from app.features import MODEL_FEATURES, build_features  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "model_meta.json"
DATA_PATH = ROOT / "dataset" / "phishing_url_features.csv"
OUT_PATH = ROOT / "models" / "external_eval.json"
AGE_CACHE_PATH = ROOT / "data" / "eval" / "domain_age_cache.json"

OPENPHISH_URL = "https://openphish.com/feed.txt"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"

# Registrable-domain suffixes common enough to matter for a top-sites list.
TWO_PART_TLDS = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "net.uk",
    "com.au", "net.au", "org.au", "co.nz", "co.jp", "ne.jp", "or.jp",
    "co.id", "ac.id", "or.id", "web.id", "co.in", "net.in", "org.in",
    "com.br", "net.br", "org.br", "com.mx", "com.ar", "com.co",
    "com.tr", "com.cn", "com.tw", "com.hk", "com.sg", "com.my",
    "co.za", "co.kr", "com.pl", "com.ua", "com.vn", "co.th",
}


def registrable_domain(host: str) -> str:
    labels = host.lower().strip(".").split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in TWO_PART_TLDS:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host.lower()


def rdap_age_days(domain: str) -> int:
    """Days since registration, or -1 when RDAP has no answer."""
    for attempt in range(3):
        try:
            response = requests.get(
                f"https://rdap.org/domain/{domain}",
                headers={"Accept": "application/rdap+json"},
                timeout=15,
            )
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if response.status_code in (429, 500, 502, 503):
            time.sleep(2 * (attempt + 1))  # rdap.org throttles bursts
            continue
        if response.status_code != 200:
            return -1
        events = response.json().get("events", [])
        stamps = [
            event["eventDate"]
            for event in events
            if event.get("eventAction") == "registration"
        ]
        if not stamps:
            return -1
        try:
            created = datetime.fromisoformat(stamps[0].replace("Z", "+00:00"))
        except ValueError:
            return -1
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - created).days, 0)
    return -1


def whois_age_days(domain: str) -> int:
    """Fallback for ccTLDs without RDAP (e.g. .ru); same source as the app."""
    try:
        import whois  # python-whois

        record = whois.whois(domain)
        created = record.creation_date
        if isinstance(created, list):
            created = created[0]
        if not created:
            return -1
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - created).days, 0)
    except Exception:
        return -1


def resolve_age(host: str) -> tuple[str, int]:
    """Age for the registrable domain, with one parent-domain retry."""
    domain = registrable_domain(host)
    age = rdap_age_days(domain)
    if age == -1 and domain.count(".") >= 2:
        age = rdap_age_days(domain.split(".", 1)[1])
    if age == -1:
        age = whois_age_days(domain)
    if age == -1 and domain.count(".") >= 2:
        age = whois_age_days(domain.split(".", 1)[1])
    return domain, age


def load_training_domains() -> set[str]:
    domains: set[str] = set()
    with open(DATA_PATH, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            host = (row["domain"] or "").lower()
            domains.add(host)
            domains.add(registrable_domain(host))
    return domains


def openphish_urls(limit: int) -> list[str]:
    response = requests.get(OPENPHISH_URL, timeout=20)
    response.raise_for_status()
    urls, seen = [], set()
    for line in response.text.splitlines():
        url = line.strip()
        if url.startswith("http") and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls[:limit]


def tranco_urls(limit: int, exclude: set[str]) -> list[str]:
    response = requests.get(TRANCO_URL, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        name = archive.namelist()[0]
        text = archive.read(name).decode("utf-8", "ignore")
    urls, seen = [], set()
    for line in text.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) != 2:
            continue
        host = parts[1].strip().lower()
        if not host or host in seen:
            continue
        if host in exclude or registrable_domain(host) in exclude:
            continue
        seen.add(host)
        urls.append(f"https://{host}/")
        if len(urls) >= limit:
            break
    return urls


def setup_scraper(age_cache: dict[str, int]) -> None:
    """Serve domain age from the pre-resolved cache; skip HTML snapshots."""

    def cached_age(host: str) -> int:
        return age_cache.get(registrable_domain(host), -1)

    scraper._domain_age_days = cached_age  # noqa: SLF001 - eval hook
    scraper._save_html = lambda html: None  # noqa: SLF001


def analyze(url: str, model, feature_names: list[str]) -> dict:
    try:
        meta = scraper.scrape(url)
    except Exception as exc:  # scraper should never raise, but stay safe
        meta = {
            "reachable": False,
            "note": f"{type(exc).__name__}: {exc}",
            "ssl_valid": False,
            "redirect_count": 0,
            "has_login_form": False,
            "domain_age_days": -1,
        }
    features = build_features(url, meta)
    row = [[features[name] for name in feature_names]]
    classes = list(model.classes_)
    probability = float(model.predict_proba(row)[0][classes.index("phishing")])
    return {
        "url": url,
        "reachable": bool(meta.get("reachable")),
        "has_login_form": bool(meta.get("has_login_form")),
        "redirect_count": int(meta.get("redirect_count") or 0),
        "domain_age_days": int(features["domain_age_days"]),
        "p_phishing": round(probability, 4),
        "predicted": "phishing" if probability >= 0.5 else "aman",
    }


def summarize(rows: list[dict], threshold: float, label: str) -> dict:
    tp = sum(1 for r in rows if r["truth"] == "phishing" and r["p_phishing"] >= threshold)
    fn = sum(1 for r in rows if r["truth"] == "phishing" and r["p_phishing"] < threshold)
    fp = sum(1 for r in rows if r["truth"] == "aman" and r["p_phishing"] >= threshold)
    tn = sum(1 for r in rows if r["truth"] == "aman" and r["p_phishing"] < threshold)
    total = len(rows)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "name": label,
        "threshold": threshold,
        "rows": total,
        "accuracy": round(accuracy, 4),
        "labels": ["aman", "phishing"],
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "phishing_precision": round(precision, 4),
        "phishing_recall": round(recall, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=150, help="URLs per class")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]

    print("mengunduh feed dan daftar URL ...")
    training_domains = load_training_domains()
    phishing = openphish_urls(args.limit)
    legit = tranco_urls(args.limit, training_domains)
    hosts = {urlparse(u).hostname or "" for u in phishing + legit}
    print(f"phishing (OpenPhish): {len(phishing)} URL, unik host "
          f"{len({urlparse(u).hostname for u in phishing})}")
    print(f"aman (Tranco): {len(legit)} domain")

    age_cache: dict[str, int] = {}
    if AGE_CACHE_PATH.exists():
        age_cache = json.loads(AGE_CACHE_PATH.read_text(encoding="utf-8"))
    wanted = {registrable_domain(h) for h in hosts if h}
    missing = sorted(wanted - age_cache.keys())
    print(f"umur domain: {len(wanted)} domain, {len(missing)} perlu dicari ...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for domain, age in pool.map(
            lambda d: resolve_age(d), missing
        ):
            age_cache[domain] = age
    AGE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGE_CACHE_PATH.write_text(json.dumps(age_cache, indent=2), encoding="utf-8")
    unknown = sum(1 for d in wanted if age_cache.get(d, -1) == -1)
    print(f"umur domain tidak diketahui: {unknown} dari {len(wanted)}")
    setup_scraper(age_cache)

    jobs = [(url, "phishing") for url in phishing] + [(url, "aman") for url in legit]
    print(f"menganalisis {len(jobs)} URL dengan {args.workers} worker ...")

    def run(job):
        url, truth = job
        result = analyze(url, model, feature_names)
        result["truth"] = truth
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))

    for row in rows:
        flag = "" if row["truth"] == row["predicted"] else "  <-- salah"
        print(f"{row['truth']:>8} p={row['p_phishing']:.2f} "
              f"age={row['domain_age_days']:>5} redir={row['redirect_count']} "
              f"form={int(row['has_login_form'])} reach={int(row['reachable'])} "
              f"{row['url'][:80]}{flag}")

    result = {
        "model_version": meta["version"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "phishing": "OpenPhish public feed (https://openphish.com/feed.txt)",
            "aman": "Tranco top-1M (https://tranco-list.eu), training domains removed",
        },
        "domain_age_source": "RDAP (rdap.org); -1 when lookup fails",
        "rows": len(rows),
        "label_counts": dict(Counter(row["truth"] for row in rows)),
        "reachable": {
            "phishing": sum(1 for r in rows if r["truth"] == "phishing" and r["reachable"]),
            "aman": sum(1 for r in rows if r["truth"] == "aman" and r["reachable"]),
        },
        "binary_0_5": summarize(rows, 0.5, "model.predict (P(phishing) >= 0.5)"),
        "operational_0_65": summarize(rows, 0.65, "label phishing di /scan (>= 0.65)"),
        "mencurigakan_0_35_0_65": sum(
            1 for r in rows if 0.35 <= r["p_phishing"] < 0.65
        ),
        "details": rows,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print()
    for key in ("binary_0_5", "operational_0_65"):
        summary = result[key]
        print(f"{summary['name']}: akurasi {summary['accuracy']:.4f} "
              f"({summary['rows']} URL)")
        print(f"  CM [aman, phishing] = {summary['confusion_matrix']}")
        print(f"  precision phishing {summary['phishing_precision']:.4f}, "
              f"recall {summary['phishing_recall']:.4f}")
    print(f"mencurigakan (0.35-0.65): {result['mencurigakan_0_35_0_65']}")
    print(f"tersimpan: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
