import json
from pathlib import Path

import joblib

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"
META_PATH = MODEL_DIR / "model_meta.json"

DEFAULT_THRESHOLDS = {"phishing": 0.65, "mencurigakan": 0.35}

_cache: dict = {}


class ModelNotReady(Exception):
    pass


def load() -> tuple:
    if not _cache:
        try:
            _cache["model"] = joblib.load(MODEL_PATH)
            _cache["meta"] = json.loads(META_PATH.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError) as exc:
            raise ModelNotReady(
                "Model belum ada. Jalankan: python scripts/prepare_dataset.py lalu "
                "python scripts/train_model.py"
            ) from exc
    return _cache["model"], _cache["meta"]


def predict(features: dict) -> tuple[str, float, dict, str]:
    """Return (label, confidence, probabilities, model version).

    The model is binary (aman/phishing). The three API labels come from the
    phishing probability: high = phishing, middle = mencurigakan, low = aman.
    Confidence is the strength of the safe/phishing decision (max(p, 1-p)).
    """
    model, meta = load()
    names = meta["feature_names"]
    row = [[features[n] for n in names]]
    classes = list(model.classes_)
    probabilities = model.predict_proba(row)[0]
    p_phishing = float(probabilities[classes.index("phishing")])
    thresholds = meta.get("thresholds", DEFAULT_THRESHOLDS)

    if p_phishing >= thresholds["phishing"]:
        label = "phishing"
    elif p_phishing >= thresholds["mencurigakan"]:
        label = "mencurigakan"
    else:
        label = "aman"

    return (
        label,
        max(p_phishing, 1 - p_phishing),
        {"aman": round(1 - p_phishing, 4), "phishing": round(p_phishing, 4)},
        meta["version"],
    )
