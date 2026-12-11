"""Best-effort page metadata collection. Never raises for a bad or slow site."""

import hashlib
import ipaddress
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PhishingDetector/1.0; academic project)"}
TIMEOUT = 8
MAX_HTML_BYTES = 300_000
HTML_DIR = Path(__file__).resolve().parent.parent / "data" / "html"


def _empty_meta(note: str) -> dict:
    return {
        "reachable": False,
        "note": note,
        "page_title": None,
        "ssl_valid": False,
        "redirect_count": 0,
        "has_login_form": False,
        "domain_age_days": -1,
        "raw_html_path": None,
    }


def _ssl_valid(host: str) -> bool:
    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=5) as sock:
            with context.wrap_socket(sock, server_hostname=host):
                return True
    except Exception:
        return False


def _domain_age_days(domain: str) -> int:
    def lookup() -> int:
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

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lookup).result(timeout=12)
    except Exception:
        return -1


def _is_private_host(host: str) -> bool:
    """Block SSRF: never fetch loopback, private or link-local addresses."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    return any(ipaddress.ip_address(info[4][0]).is_private for info in infos)


def _robots_allows(url: str) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = requests.get(robots_url, headers=HEADERS, timeout=5)
        if response.status_code >= 400:
            return True
        parser.parse(response.text.splitlines())
        return parser.can_fetch(HEADERS["User-Agent"], url)
    except Exception:
        return True


def _save_html(html: str) -> str:
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(html.encode("utf-8", "ignore")).hexdigest() + ".html"
    (HTML_DIR / name).write_text(html[:MAX_HTML_BYTES], encoding="utf-8", errors="ignore")
    return str((HTML_DIR / name).relative_to(HTML_DIR.parent.parent))


def scrape(url: str) -> dict:
    meta = _empty_meta("Halaman tidak dapat diakses")
    parsed = urlparse(url)
    host = parsed.hostname or ""

    if _is_private_host(host):
        return _empty_meta("Host privat/internal tidak diambil; hanya fitur URL yang dianalisis")

    if not _robots_allows(url):
        return _empty_meta("Diblokir robots.txt; hanya fitur URL yang dianalisis")

    try:
        response = requests.get(
            url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True
        )
    except requests.RequestException as exc:
        meta["note"] = f"Halaman tidak dapat diakses ({type(exc).__name__}); hanya fitur URL yang dianalisis"
        meta["domain_age_days"] = _domain_age_days(host) if "." in host else -1
        return meta

    soup = BeautifulSoup(response.text, "html.parser")
    password_form = any(
        form.find("input", {"type": "password"}) for form in soup.find_all("form")
    )
    title = soup.title.get_text(strip=True) if soup.title else None

    return {
        "reachable": True,
        "note": None,
        "page_title": title,
        "ssl_valid": _ssl_valid(host),
        "redirect_count": len(response.history),
        "has_login_form": password_form,
        "domain_age_days": _domain_age_days(host) if "." in host else -1,
        "raw_html_path": _save_html(response.text),
    }
