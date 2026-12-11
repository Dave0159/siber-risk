import re
from urllib.parse import urlparse

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "account", "update", "secure", "banking",
    "password", "confirm", "free", "bonus", "hadiah", "promo", "wallet",
    "paypal", "webscr", "token", "auth",
]

FEATURE_NAMES = [
    "url_length",
    "subdomain_count",
    "suspicious_keyword_count",
    "special_char_ratio",
    "digit_ratio",
    "hyphen_count",
    "has_ip",
    "has_at",
    "path_depth",
    "has_https",
    "domain_age_days",
    "ssl_valid",
    "redirect_count",
    "has_login_form",
]

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# Features the model uses. ssl_valid is scraped and shown, but the public
# training data has no certificate status, so the model must not depend on it.
MODEL_FEATURES = [name for name in FEATURE_NAMES if name != "ssl_valid"]


def build_features(url: str, meta: dict) -> dict:
    """Turn a URL plus scraped page metadata into the model's feature dict.

    meta keys: domain_age_days, ssl_valid, redirect_count, has_login_form.
    Unknown domain age is -1, never a guessed value.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    # www is not a subdomain signal; count it away so bare domains look normal.
    host_no_www = host[4:] if host.startswith("www.") else host
    lower = url.lower()
    age = meta.get("domain_age_days")

    return {
        "url_length": len(url),
        "subdomain_count": max(len(host_no_www.split(".")) - 2, 0),
        "suspicious_keyword_count": sum(k in lower for k in SUSPICIOUS_KEYWORDS),
        "special_char_ratio": round(sum(not c.isalnum() for c in url) / max(len(url), 1), 4),
        "digit_ratio": round(sum(c.isdigit() for c in url) / max(len(url), 1), 4),
        "hyphen_count": host.count("-"),
        "has_ip": int(bool(IP_RE.match(host))),
        "has_at": int("@" in url),
        "path_depth": len([p for p in parsed.path.split("/") if p]),
        "has_https": int(parsed.scheme == "https"),
        "domain_age_days": age if isinstance(age, int) and age >= 0 else -1,
        "ssl_valid": int(bool(meta.get("ssl_valid"))),
        "redirect_count": int(meta.get("redirect_count") or 0),
        "has_login_form": int(bool(meta.get("has_login_form"))),
    }


def explain(features: dict) -> list[str]:
    """Short human-readable reasons, strongest first. Advisory only."""
    reasons = []
    age = features["domain_age_days"]
    if age == -1:
        reasons.append("Umur domain tidak diketahui")
    elif age < 30:
        reasons.append(f"Domain baru ({age} hari)")
    if not features["has_https"]:
        reasons.append("Tidak memakai HTTPS")
    elif not features["ssl_valid"]:
        reasons.append("Sertifikat SSL tidak valid")
    if features["redirect_count"] >= 3:
        reasons.append(f"{features['redirect_count']} redirect berlapis")
    if features["has_login_form"]:
        reasons.append("Ada form input password")
    if features["suspicious_keyword_count"] >= 2:
        reasons.append(f"{features['suspicious_keyword_count']} kata kunci mencurigakan di URL")
    if features["has_ip"]:
        reasons.append("Host berupa alamat IP")
    if features["has_at"]:
        reasons.append("URL memakai '@' (menyembunyikan host asli)")
    if features["subdomain_count"] >= 3:
        reasons.append(f"{features['subdomain_count']} subdomain")
    if features["url_length"] > 75:
        reasons.append("URL sangat panjang")
    return reasons[:6] or ["Tidak ada sinyal risiko yang menonjol"]
