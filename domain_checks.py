"""Layers around the ML model: trusted-domain check and the final verdict.

Final decision order:
  1. Trusted domain (list + brand-operated TLDs)  -> Trusted
  2. ML model score                               -> Low risk / Suspicious / Phishing
"""
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

_extract = tldextract.TLDExtract(suffix_list_urls=None)  # bundled suffix list, no network

BASE_DIR = Path(__file__).resolve().parent
TRUSTED_FILE = BASE_DIR / "trusted_domains.txt"

# Small starter list. For real coverage, add a top-sites list to trusted_domains.txt
# (see make_trusted_list.py).
BUILTIN_TRUSTED = {
    "google.com", "youtube.com", "amazon.com", "microsoft.com", "apple.com",
    "wikipedia.org", "github.com", "python.org", "stackoverflow.com",
    "linkedin.com", "facebook.com", "instagram.com", "whatsapp.com",
    "twitter.com", "x.com", "paypal.com", "netflix.com", "coursera.org",
    "mozilla.org", "cloudflare.com", "oracle.com", "ibm.com", "adobe.com",
}

# Top-level domains that only the brand itself can register under.
# Review this list before relying on it.
BRAND_TLDS = {"aws", "amazon", "google", "youtube", "microsoft", "azure", "bing", "apple"}

# Hosts where ANYONE can publish pages. They are never trusted, even when the
# parent domain (e.g. google.com) is on the trusted list.
SHARED_HOSTS = {
    "sites.google.com", "docs.google.com", "drive.google.com", "forms.gle",
    "storage.googleapis.com", "firebaseapp.com", "web.app", "github.io",
    "githubusercontent.com", "gitlab.io", "pages.dev", "workers.dev",
    "netlify.app", "vercel.app", "herokuapp.com", "blogspot.com", "weebly.com",
    "wixsite.com", "notion.site", "amazonaws.com", "cloudfront.net",
    "azurewebsites.net", "blob.core.windows.net", "sharepoint.com",
    "forms.office.com", "typeform.com",
}

# Verdict cut-offs (probabilities, 0-1)
PHISHING_MIN = 0.50       # the phishing cut-off is never lower than this
SUSPICIOUS_FROM = 0.30    # scores from here up to the phishing cut-off = Suspicious


def load_trusted_domains():
    trusted = set(BUILTIN_TRUSTED)
    if TRUSTED_FILE.exists():
        for line in TRUSTED_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip().lower()
            if line and not line.startswith("#"):
                trusted.add(line)
    return trusted


def get_domain_parts(url):
    u = str(url).strip()
    empty = {"host": "", "domain": "", "suffix": "", "has_userinfo": False, "scheme": ""}
    try:
        parsed = urlsplit(u if "://" in u else "//" + u)
        host = (parsed.hostname or "").lower()
        has_userinfo = parsed.username is not None or parsed.password is not None
        scheme = (parsed.scheme or "").lower()
    except ValueError:
        return empty
    if not host:
        return empty
    parts = _extract(host)
    domain = getattr(parts, "top_domain_under_public_suffix", "") or getattr(parts, "registered_domain", "")
    return {"host": host, "domain": domain or "", "suffix": parts.suffix or "",
            "has_userinfo": has_userinfo, "scheme": scheme}


def trusted_domain_match(url, trusted):
    """Return a short reason string if the URL's domain is trusted, otherwise None."""
    p = get_domain_parts(url)
    host, domain, suffix = p["host"], p["domain"], p["suffix"]
    if not host or not domain:
        return None                      # empty or IP address
    if p["scheme"] not in ("", "http", "https"):
        return None
    if p["has_userinfo"] or "xn--" in host:
        return None                      # user@host tricks and look-alike (punycode) hosts
    if any(host == h or host.endswith("." + h) for h in SHARED_HOSTS):
        return None                      # user-content hosting
    if domain in trusted:
        return f"{domain} is on the trusted-domain list"
    if suffix in BRAND_TLDS:
        return f".{suffix} is a brand-operated top-level domain"
    return None


def assess(url, probability_pct, threshold, trusted):
    """Combine the trusted-domain check with the ML score into a final verdict."""
    p = probability_pct / 100.0
    phishing_cut = max(float(threshold), PHISHING_MIN)
    trust_reason = trusted_domain_match(url, trusted)

    if trust_reason:
        return {"verdict": "Trusted", "prediction": "Legitimate",
                "reason": f"Domain check: {trust_reason}. The model score is shown for "
                          f"transparency but does not change this verdict."}
    if p >= phishing_cut:
        return {"verdict": "Phishing", "prediction": "Phishing",
                "reason": f"The model score ({probability_pct:.0f}%) is above the phishing "
                          f"cut-off ({phishing_cut:.0%}), and the domain is not on the trusted list."}
    if p >= SUSPICIOUS_FROM:
        return {"verdict": "Suspicious", "prediction": "Suspicious",
                "reason": f"The model score ({probability_pct:.0f}%) is in the uncertain range "
                          f"({SUSPICIOUS_FROM:.0%} to {phishing_cut:.0%}), and the domain is not "
                          f"on the trusted list."}
    return {"verdict": "Low risk", "prediction": "Legitimate",
            "reason": f"The model score ({probability_pct:.0f}%) is below {SUSPICIOUS_FROM:.0%}. "
                      f"The domain is not on the trusted list, so its identity is unverified."}
