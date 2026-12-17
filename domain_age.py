"""Domain-age layer (RDAP).

Newly registered domains are a strong phishing signal. This module looks up the
registration date of the URL's registered domain through public RDAP servers
(via the rdap.org redirector) and can UPGRADE a verdict, never clear one:
an old domain can still be compromised, so age is only used to add suspicion.

Only the domain name is sent to the registry. The website itself is never visited.
"""
import re
import time
from datetime import datetime, timezone

import requests

from domain_checks import get_domain_parts

RDAP_URL = "https://rdap.org/domain/{domain}"
TIMEOUT = (3, 5)                 # connect, read (seconds)
MAX_RESPONSE_BYTES = 1_000_000

VERY_NEW_DAYS = 30               # upgrades the verdict one level
NEW_DAYS = 180                   # added as a note only
ESTABLISHED_DAYS = 730           # note only: age never clears a verdict

OK_CACHE_SECONDS = 24 * 3600     # successful lookups
FAIL_CACHE_SECONDS = 10 * 60     # failed lookups are retried sooner
_cache = {}                      # domain -> (stored_at, result)

_DOMAIN_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")


def humanize_days(days):
    if days < 1:
        return "less than a day"
    if days < 60:
        return f"{days} day{'s' if days != 1 else ''}"
    if days < 730:
        months = days // 30
        return f"about {months} months"
    years = days // 365
    return f"about {years} years"


def _parse_date(text):
    text = str(text).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        dt = datetime.strptime(text[:10], "%Y-%m-%d")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _unavailable(reason):
    return {"status": "unavailable", "reason": reason, "age_days": None,
            "created": None, "label": "Unavailable"}


def _lookup(domain):
    if not _DOMAIN_RE.match(domain) or len(domain) > 253:
        return _unavailable("domain name could not be queried")
    try:
        resp = requests.get(RDAP_URL.format(domain=domain), timeout=TIMEOUT,
                            headers={"Accept": "application/rdap+json, application/json"},
                            allow_redirects=True)
    except requests.RequestException:
        return _unavailable("registry could not be reached")

    if resp.status_code == 404:
        return _unavailable("no RDAP record for this domain or TLD")
    if resp.status_code != 200:
        return _unavailable(f"registry returned status {resp.status_code}")
    if len(resp.content) > MAX_RESPONSE_BYTES:
        return _unavailable("registry response too large")

    try:
        data = resp.json()
        created = None
        for event in data.get("events", []):
            if str(event.get("eventAction", "")).lower() == "registration":
                created = _parse_date(event.get("eventDate"))
                break
    except (ValueError, TypeError, AttributeError):
        return _unavailable("registry response could not be read")

    if created is None:
        return _unavailable("registration date not published")

    days = (datetime.now(timezone.utc) - created).days
    if days < 0:
        return _unavailable("registration date is in the future")
    return {"status": "ok", "reason": "", "age_days": days,
            "created": created.date().isoformat(), "label": humanize_days(days)}


def lookup_domain_age(url):
    """Return the domain-age result for a URL (cached)."""
    domain = get_domain_parts(url)["domain"].lower()
    if not domain:
        return _unavailable("no registered domain (IP address or invalid URL)")

    cached = _cache.get(domain)
    if cached:
        stored_at, result = cached
        ttl = OK_CACHE_SECONDS if result["status"] == "ok" else FAIL_CACHE_SECONDS
        if time.time() - stored_at < ttl:
            return result

    result = _lookup(domain)
    _cache[domain] = (time.time(), result)
    return result


def skipped_age(reason):
    return {"status": "skipped", "reason": reason, "age_days": None,
            "created": None, "label": "Not checked"}


def apply_age(decision, age):
    """Return a copy of the decision, upgraded if the domain is very new."""
    out = dict(decision)
    if age["status"] != "ok":
        return out

    days, label, created = age["age_days"], age["label"], age["created"]
    verdict = out["verdict"]

    if days < VERY_NEW_DAYS:
        if verdict == "Low risk":
            out.update(verdict="Suspicious", prediction="Suspicious")
            out["reason"] += (f" The domain was registered only {label} ago ({created}), "
                              f"which upgraded the verdict from Low risk to Suspicious.")
        elif verdict == "Suspicious":
            out.update(verdict="Phishing", prediction="Phishing")
            out["reason"] += (f" The domain was registered only {label} ago ({created}), "
                              f"which upgraded the verdict from Suspicious to Phishing.")
        elif verdict == "Phishing":
            out["reason"] += f" The domain is also very new (registered {label} ago)."
    elif days < NEW_DAYS:
        if verdict in ("Suspicious", "Phishing"):
            out["reason"] += f" The domain is relatively new (registered {label} ago)."
    elif days >= ESTABLISHED_DAYS and verdict in ("Suspicious", "Phishing"):
        out["reason"] += (f" The domain is established ({label} old). Age does not clear a "
                          f"verdict: legitimate sites can be compromised.")
    return out
