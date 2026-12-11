"""Build the training CSV from a public PhishTank-derived URL benchmark.

Source: Vrbancic et al. (2020), "Datasets for phishing websites detection",
Data in Brief, CC BY 4.0. Mirror: huggingface.co/datasets/pirocheto/phishing-url
(11,430 URLs: 50% PhishTank phishing, 50% legitimate Alexa/Common Crawl pages).
The result is committed as dataset/phishing_url_features.csv, so this script
only needs to run again when the feature extractor changes.

Needs pyarrow (pip install -r requirements-dev.txt).

Usage: python scripts/prepare_dataset.py
"""

import csv
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import pyarrow.parquet as pq
except ImportError:
    raise SystemExit("pyarrow belum ada. Jalankan: pip install -r requirements-dev.txt")

from app.features import MODEL_FEATURES, build_features  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "dataset" / "phishing_url_features.csv"
SPLITS = ("train", "test")
BASE_URL = "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data"


def read_rows() -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        path = RAW_DIR / f"vrbancic_{split}.parquet"
        if not path.exists():
            print(f"mengunduh {split}.parquet ...")
            urllib.request.urlretrieve(f"{BASE_URL}/{split}.parquet", path)
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def main() -> int:
    rows = read_rows()
    counts = Counter()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["url", "domain", "label", *MODEL_FEATURES])

        for row in rows:
            url = row["url"]
            page = {
                "domain_age_days": int(row["domain_age"]),
                "ssl_valid": False,  # not in the source data and not a model feature
                "redirect_count": int(row["nb_redirection"]),
                "has_login_form": int(row["login_form"]),
            }
            features = build_features(url, page)
            label = "phishing" if row["status"] == "phishing" else "aman"
            host = (urlparse(url).hostname or "").lower()
            writer.writerow([url, host, label, *[features[name] for name in MODEL_FEATURES]])
            counts[label] += 1

    print(f"tersimpan: {OUT_PATH}")
    print(f"baris: {sum(counts.values())}, label: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
