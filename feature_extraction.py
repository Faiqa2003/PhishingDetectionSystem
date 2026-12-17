"""URL feature extraction.
Keep this file next to the trained model: the app must import the SAME code."""
import math
import ipaddress
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update", "secure", "banking", "password",
    "signin", "confirm", "wallet", "free", "bonus", "suspend", "payment",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc",
}

FEATURE_COLUMNS = [
    "url_length", "hostname_length", "path_length", "query_length",
    "dot_count", "hyphen_count", "underscore_count", "slash_count",
    "question_count", "equal_count", "ampersand_count", "at_count",
    "percent_count", "digit_count", "letter_count", "special_count",
    "digit_ratio", "special_ratio", "is_https", "is_ip", "subdomain_count",
    "has_port", "entropy", "suspicious_word_count",
    "path_depth", "hostname_digit_count", "hostname_hyphen_count",
    "has_punycode", "is_shortener", "tld_length",
]


def extract_url_features(raw_url):
    url = str(raw_url).strip()

    # Parse safely (urlsplit can raise ValueError on malformed URLs)
    try:
        parsed = urlsplit(url if "://" in url else "//" + url)
        scheme = (parsed.scheme or "").lower()
        hostname = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""
        try:
            has_port = int(parsed.port is not None)
        except ValueError:
            has_port = 0
    except ValueError:
        scheme, hostname, path, query, has_port = "", "", "", "", 0

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    n = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special = sum(not c.isalnum() for c in url)

    if n:
        entropy = -sum((c / n) * math.log2(c / n) for c in Counter(url).values())
    else:
        entropy = 0.0

    url_lower = url.lower()
    host_no_www = hostname[4:] if hostname.startswith("www.") else hostname

    return {
        "url_length": n,
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "underscore_count": url.count("_"),
        "slash_count": url.count("/"),
        "question_count": url.count("?"),
        "equal_count": url.count("="),
        "ampersand_count": url.count("&"),
        "at_count": url.count("@"),
        "percent_count": url.count("%"),
        "digit_count": digits,
        "letter_count": letters,
        "special_count": special,
        "digit_ratio": digits / n if n else 0.0,
        "special_ratio": special / n if n else 0.0,
        "is_https": int(scheme == "https"),
        "is_ip": is_ip,
        "subdomain_count": max(len(hostname.split(".")) - 2, 0) if hostname and not is_ip else 0,
        "has_port": has_port,
        "entropy": entropy,
        # substring count (works for 'account_update', 'secureloginpage', ...)
        "suspicious_word_count": sum(url_lower.count(w) for w in SUSPICIOUS_WORDS),
        "path_depth": len([p for p in path.split("/") if p]),
        "hostname_digit_count": sum(c.isdigit() for c in hostname),
        "hostname_hyphen_count": hostname.count("-"),
        "has_punycode": int("xn--" in hostname),
        "is_shortener": int(host_no_www in SHORTENERS),
        "tld_length": len(hostname.rsplit(".", 1)[-1]) if ("." in hostname and not is_ip) else 0,
    }


def extract_features_df(urls):
    """Return a float32 DataFrame with columns in FEATURE_COLUMNS order."""
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS).astype(np.float32)
