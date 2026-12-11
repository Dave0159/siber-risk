"""Train the phishing classifier on the PhishTank-derived URL benchmark.

Training data: dataset/phishing_url_features.csv, built by prepare_dataset.py
from Vrbancic et al. (2020), Data in Brief, CC BY 4.0 (11,430 URLs).
The test split is grouped by domain, so the same site cannot appear in both
train and test. Metrics are written to models/model_meta.json.

Usage: python scripts/train_model.py
"""

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from app.features import MODEL_FEATURES  # noqa: E402

DATA_PATH = ROOT / "dataset" / "phishing_url_features.csv"
MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "model_meta.json"
VERSION = "rf-phishtank-v3"
THRESHOLDS = {"phishing": 0.65, "mencurigakan": 0.35}
DATASET_NAME = "PhishTank + Alexa URL benchmark (Vrbancic et al. 2020, via pirocheto/phishing-url)"


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise SystemExit(
            f"{DATA_PATH} belum ada. Jalankan: python scripts/prepare_dataset.py"
        )
    X, y, groups = [], [], []
    with open(DATA_PATH, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            X.append([float(row[name]) for name in MODEL_FEATURES])
            y.append(row["label"])
            groups.append(row["domain"] or row["url"])
    return np.array(X, dtype=float), np.array(y), np.array(groups)


def main() -> int:
    X, y, groups = load_dataset()
    print(f"data: {X.shape[0]} baris, {X.shape[1]} fitur, label {dict(Counter(y))}")
    print(f"domain unik: {len(set(groups))}")

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))

    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(X[train_idx], y[train_idx])

    predictions = model.predict(X[test_idx])
    accuracy = accuracy_score(y[test_idx], predictions)
    labels = ["aman", "phishing"]
    matrix = confusion_matrix(y[test_idx], predictions, labels=labels)
    report = classification_report(y[test_idx], predictions, output_dict=True, zero_division=0)

    print(f"\nAkurasi uji: {accuracy:.4f} ({len(test_idx)} URL, split per domain)")
    print(f"Confusion matrix {labels}:\n{matrix}")
    print(classification_report(y[test_idx], predictions, zero_division=0))

    if accuracy < 0.85:
        print("FAIL: akurasi di bawah 0.85")
        return 1

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    META_PATH.write_text(
        json.dumps(
            {
                "version": VERSION,
                "feature_names": MODEL_FEATURES,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "thresholds": THRESHOLDS,
                "dataset": {
                    "name": DATASET_NAME,
                    "license": "CC BY 4.0",
                    "rows": int(X.shape[0]),
                    "train_rows": int(len(train_idx)),
                    "test_rows": int(len(test_idx)),
                    "split": "GroupShuffleSplit by domain, 20% test",
                    "class_counts": {k: int(v) for k, v in Counter(y).items()},
                },
                "metrics": {
                    "accuracy": round(float(accuracy), 4),
                    "labels": labels,
                    "confusion_matrix": matrix.tolist(),
                    "per_class": {
                        label: {
                            key: round(float(report[label][key]), 4)
                            for key in ("precision", "recall", "f1-score")
                        }
                        for label in labels
                    },
                },
                "label_mapping": {
                    "rule": "P(phishing) >= 0.65 -> phishing, >= 0.35 -> mencurigakan, else aman",
                    **THRESHOLDS,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {MODEL_PATH} and {META_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
