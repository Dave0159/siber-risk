from app.features import FEATURE_NAMES, build_features, explain


def test_phishing_url_signals():
    url = "http://paypal-verify-login.xyz/account/update?id=12"
    features = build_features(url, {"domain_age_days": 5, "ssl_valid": False})
    assert features["suspicious_keyword_count"] >= 2
    assert features["has_https"] == 0
    assert features["hyphen_count"] == 2
    assert set(features) == set(FEATURE_NAMES)
    assert any("Domain baru" in reason for reason in explain(features))


def test_safe_url_features():
    features = build_features(
        "https://google.com/search?q=test",
        {"domain_age_days": 5000, "ssl_valid": True, "redirect_count": 0},
    )
    assert features["subdomain_count"] == 0
    assert features["domain_age_days"] == 5000
    assert 0 <= features["special_char_ratio"] <= 1
    assert features["has_ip"] == 0


def test_unknown_domain_age_is_minus_one():
    features = build_features("https://example.com", {"domain_age_days": None})
    assert features["domain_age_days"] == -1
