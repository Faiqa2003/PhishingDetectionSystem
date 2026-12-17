import json
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from scipy.sparse import csr_matrix, hstack

import feature_extraction as fe
from domain_checks import assess, load_trusted_domains
from domain_age import lookup_domain_age, apply_age, skipped_age

extract_url_features = fe.extract_url_features

st.set_page_config(page_title="URL-Phish | AI Security Scanner",
                   page_icon="🛡️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0b1120;
    --surface: #172235;
    --surface-border: #293b52;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

/* Main content */
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid var(--surface-border);
}

[data-testid="stSidebar"] h1 {
    color: var(--accent);
    font-weight: 800;
}

/* Headings */
h1, h2, h3, h4 {
    color: #f1f5f9;
    font-weight: 700;
}

p, label, .stCaption {
    color: var(--text);
}

/* Metrics */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--surface-border);
    padding: 18px;
    border-radius: 12px;
    min-height: 112px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stMetricValue"] {
    color: var(--accent);
    font-weight: 700;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #0284c7;
    color: white;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 18px;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #0369a1;
    color: white;
    border-color: var(--accent);
}

/* Inputs */
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background: var(--surface);
    color: white;
    border-radius: 8px;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid var(--surface-border);
    border-radius: 10px;
    overflow: hidden;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid var(--surface-border);
    border-radius: 10px;
    background: var(--surface);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: var(--surface-border);
}

/* Long URLs */
code {
    overflow-wrap: anywhere;
    word-break: break-word;
}

/* Responsive layout */
@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    h1 {
        font-size: 26px !important;
    }

    [data-testid="stMetric"] {
        padding: 12px;
        min-height: 90px;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------------- CONSTANTS ----------------
MODEL_DIR = Path(__file__).resolve().parent / "phishing_model"

FEATURE_GROUPS = {
    "URL Structure": ["url_length", "hostname_length", "path_length", "query_length",
                      "dot_count", "slash_count", "hyphen_count", "underscore_count",
                      "path_depth", "tld_length"],
    "Character Analysis": ["digit_count", "letter_count", "special_count",
                           "digit_ratio", "special_ratio", "entropy"],
    "Security Indicators": ["is_https", "is_ip", "subdomain_count", "has_port",
                            "suspicious_word_count", "hostname_digit_count",
                            "hostname_hyphen_count", "has_punycode", "is_shortener"],
    "Special Character Indicators": ["question_count", "equal_count", "ampersand_count",
                                     "at_count", "percent_count"],
}

PAGE_OPTIONS = ["Dashboard", "URL Scanner", "Detection History", "About Model"]


# ---------------- HELPERS ----------------
def render_html(html):
    """Strip indentation so Markdown does not show HTML as a code block."""
    st.markdown("\n".join(l.strip() for l in html.splitlines() if l.strip()),
                unsafe_allow_html=True)


def page_header(tag, title, subtitle):
    render_html(f"""
    <div style="padding:8px 0 22px 0; border-bottom:1px solid #293b52; margin-bottom:24px;">
    <div style="color:#38bdf8; font-size:12px; font-weight:700; letter-spacing:2px; margin-bottom:8px;">{tag}</div>
    <h1 style="font-size:34px; font-weight:800; margin:0 0 8px 0; color:#f1f5f9;">{title}</h1>
    <p style="color:#94a3b8; font-size:15px; margin:0;">{subtitle}</p>
    </div>
    """)


def card(title, text, border="#293b52", title_color="#38bdf8"):
    render_html(f"""
    <div style="background:#172235; padding:16px; border-radius:12px; border:1px solid {border}; margin-bottom:12px;">
    <div style="color:{title_color}; font-weight:700;">{title}</div>
    <div style="color:#cbd5e1; margin-top:6px;">{text}</div>
    </div>
    """)


def get_risk(probability, verdict):
    """Risk level follows the FINAL verdict, not the raw model score alone."""
    if verdict in ("Trusted", "Low risk"):
        return "Low", "#22c55e", "Low risk"
    if verdict == "Suspicious":
        return "Medium", "#eab308", "Uncertain, verify before trusting"
    if probability < 75:
        return "High", "#f97316", "High estimated phishing probability"
    return "Critical", "#ef4444", "Very high estimated phishing probability"


def format_value(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(value)) if value.is_integer() else f"{value:.3f}"


def get_indicators(features):
    """Convert technical URL characteristics into understandable observations."""
    f = features.get

    rules = [
        (
            f("url_length", 0) > 100,
            "Unusually long URL",
            "This web address is longer than 100 characters. Long addresses "
            "can contain complicated paths or parameters that make the "
            "destination harder to recognize."
        ),
        (
            f("is_ip", 0) == 1,
            "IP address used instead of a domain",
            "This link uses a numerical IP address rather than a conventional "
            "website domain. This can sometimes be used to disguise a destination."
        ),
        (
            f("is_https", 0) == 0,
            "Connection is not encrypted with HTTPS",
            "This link uses HTTP instead of HTTPS (or no scheme was entered). "
            "Information exchanged with the website may not have transport encryption."
        ),
        (
            f("suspicious_word_count", 0) > 0,
            "Suspicious words detected",
            "The address contains words commonly found in deceptive links, "
            "such as login, verify, account, password or payment."
        ),
        (
            f("special_count", 0) > 20,
            "Unusual number of special characters",
            "The address contains more than 20 special characters. "
            "Unusual character patterns can sometimes be used to disguise URLs."
        ),
        (
            f("subdomain_count", 0) > 2,
            "Multiple subdomains",
            "The address contains more than two subdomains. "
            "Complex domain structures can make the actual website identity "
            "harder to recognize."
        ),
        (
            f("entropy", 0) > 4.5,
            "High character randomness",
            "The address contains a relatively random combination of "
            "characters. This can occur in automatically generated or "
            "obfuscated URLs."
        ),
        (
            f("at_count", 0) > 0,
            "Unusual @ symbol",
            "The address contains an @ symbol. In some URL formats, "
            "this can make the actual destination difficult to recognize."
        ),
        (
            f("has_punycode", 0) == 1,
            "Look-alike (punycode) domain",
            "The domain uses punycode (xn--), which can be used to imitate a "
            "well-known name with look-alike characters."
        ),
        (
            f("is_shortener", 0) == 1,
            "Link shortener used",
            "This link uses a URL-shortening service, so the real destination "
            "is hidden until it is opened."
        ),
    ]

    return [
        (name, description)
        for flagged, name, description in rules
        if flagged
    ]


def go_to_scanner():
    st.session_state["navigation_page"] = "URL Scanner"


def clear_history():
    st.session_state.history = []
    st.session_state.last_scan = None


# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    # The app and the trained model must use the SAME feature code.
    expected_columns = getattr(fe, "FEATURE_COLUMNS", None)

    model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
    tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    feature_columns = list(joblib.load(MODEL_DIR / "url_feature_columns.pkl"))

    with open(MODEL_DIR / "model_info.json", encoding="utf-8") as f:
        info = json.load(f)

    if expected_columns is None or list(expected_columns) != feature_columns:
        raise ValueError(
            "feature_extraction.py next to app.py does not match the trained model. "
            "Copy phishing_model/feature_extraction.py over it and delete the __pycache__ folder."
        )

    expected_features = len(feature_columns) + len(tfidf.vocabulary_)
    if model.n_features_in_ != expected_features:
        raise ValueError(
            f"Feature mismatch: model expects {model.n_features_in_}, "
            f"but preprocessing produces {expected_features}."
        )

    return model, tfidf, feature_columns, info


@st.cache_resource
def load_trusted():
    return load_trusted_domains()


try:
    model, tfidf, feature_columns, model_info = load_model()
except FileNotFoundError as e:
    st.error(
        f"Model file not found: {e}. Keep the 'phishing_model' folder next to app.py.")
    st.stop()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

try:
    TRUSTED_DOMAINS = load_trusted()
except Exception as e:
    st.error(f"Could not load trusted domains: {e}")
    st.stop()

THRESHOLD = float(model_info.get("threshold", 0.5))


def build_metrics(info):
    m = info.get("test_metrics", {})

    def pct(key):
        return f"{m[key] * 100:.2f}%" if key in m else "n/a"

    return {
        "Accuracy": (pct("accuracy"), "Overall correct predictions"),
        "Precision": (pct("precision"), "Precision for phishing predictions"),
        "Recall": (pct("recall"), "Phishing URLs correctly detected"),
        "F1-Score": (pct("f1"), "Harmonic mean of precision and recall"),
    }


METRICS = build_metrics(model_info)
N_NUMERIC = len(feature_columns)
N_TFIDF = len(tfidf.vocabulary_)
DATASET_TOTAL = model_info.get("dataset_size", {}).get("total")


def predict_url(url, check_age=True):
    features = extract_url_features(url)
    missing = [c for c in feature_columns if c not in features]
    if missing:
        raise ValueError(f"Feature extraction is missing columns: {missing}")

    numeric = np.array([[features[c]
                       for c in feature_columns]], dtype="float32")
    combined = hstack([csr_matrix(numeric),
                       tfidf.transform([str(url).strip()])], format="csr")
    index = list(model.classes_).index(1)
    probability = float(model.predict_proba(combined)[0][index]) * 100
    probability = round(min(max(probability, 0.0), 100.0), 2)

    decision = assess(url, probability, THRESHOLD, TRUSTED_DOMAINS)

    # Domain age is only looked up for domains that are not already trusted.
    if decision["verdict"] == "Trusted":
        age = skipped_age("trusted domain")
    elif not check_age:
        age = skipped_age("turned off")
    else:
        age = lookup_domain_age(url)
        decision = apply_age(decision, age)

    return {
        "prediction": decision["prediction"],
        "verdict": decision["verdict"],
        "reason": decision["reason"],
        "probability": probability,
        "features": features,
        "age": age,
    }


# ---------------- PDF REPORT ----------------
def make_table(data, widths):
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#075985")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def generate_scan_report(scan):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    heading = styles["Heading2"]
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
                           textColor=colors.HexColor("#075985"))
    url_style = ParagraphStyle(
        "URL", parent=body, wordWrap="CJK")  # wraps long URLs

    details = [
        ["Scan Details", "Result"],
        ["Date and Time", scan["Date and Time"]],
        ["Scanned URL", Paragraph(escape(scan["URL"]), url_style)],
        ["Final Verdict", scan["Verdict"]],
        ["Verdict Basis", Paragraph(escape(scan["Verdict Reason"]), body)],
        ["Model Phishing Score", f'{scan["Phishing Probability"]:.2f}%'],
        ["Domain Age", scan["Domain Age"] +
            (f' (registered {scan["Domain Created"]})' if scan["Domain Created"] else "")],
        ["Risk Classification", scan["Risk Level"]],
    ]
    features = [["Feature", "Extracted Value"]] + [
        [name.replace("_", " ").title(), format_value(value)]
        for name, value in scan["Features"].items()
    ]

    story = [Paragraph("URL-Phish Security Scan Report", title), Spacer(1, 12),
             make_table(details, [48 * mm, 115 * mm]),
             Paragraph("URL Intelligence Analysis", heading),
             make_table(features, [80 * mm, 83 * mm]),
             Paragraph("Rule-Based Observations", heading)]

    for name, text in scan["Observations"]:
        story.append(Paragraph(f"<b>{escape(name)}:</b> {escape(text)}", body))
    if not scan["Observations"]:
        story.append(
            Paragraph("No characteristics were flagged by the rule-based checks.", body))

    story += [Paragraph("Important Disclaimer", heading), Paragraph(
        "The verdict combines a trusted-domain check with a machine-learning estimate. "
        "It is not a guarantee: a low score does not prove that a website is safe, and a "
        "trusted domain can still host harmful content on user-generated pages. "
        "Only the URL text is analyzed.", body)]

    doc.build(story)
    return buffer.getvalue()


def report_button(scan, label, key):
    stamp = scan["Date and Time"].replace(":", "-").replace(" ", "_")
    st.download_button(label, data=generate_scan_report(scan),
                       file_name=f"URL_Phish_Report_{stamp}.pdf",
                       mime="application/pdf", use_container_width=True, key=key)


# ---------------- RESULTS ----------------

def show_scan_results(scan):

    probability = scan["Phishing Probability"]
    verdict = scan["Verdict"]
    observations = scan["Observations"]
    features = scan["Features"]

    risk_level, color, description = get_risk(probability, verdict)

    # ---------------- SCAN SUMMARY ----------------

    st.divider()

    st.markdown("## Security Analysis Report")

    st.markdown("**Scanned website address**")
    render_html(f"""
    <div style="background:#172235; border:1px solid #293b52; border-radius:10px; padding:14px;
    overflow-wrap:anywhere; word-break:break-word; color:#38bdf8; font-size:14px;">
    {escape(scan["URL"])}
    </div>
    """)

    # Main verdict
    if verdict == "Phishing":
        st.error(
            "🚨 POTENTIAL PHISHING DETECTED\n\n"
            "This URL was classified as potentially phishing. "
            "Avoid entering sensitive information."
        )
    elif verdict == "Suspicious":
        st.warning(
            "⚠️ SUSPICIOUS: VERIFY BEFORE YOU TRUST IT\n\n"
            "The result is uncertain. Confirm the website's identity through "
            "an independent source before entering any information."
        )
    elif verdict == "Trusted":
        st.success(
            "✓ TRUSTED DOMAIN\n\n"
            "The domain is on the trusted list. This does not guarantee that "
            "every page on it is safe."
        )
    else:
        st.success(
            "✓ LOW RISK\n\n"
            "No strong phishing signal was found. The domain is not verified, "
            "so this does not guarantee that the website is safe."
        )

    st.info(f"**How this verdict was reached:** {scan['Verdict Reason']}")

    # ---------------- PROBABILITY ----------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Model Phishing Score",
            f"{probability:.2f}%"
        )

    with col2:
        st.metric(
            "Risk Classification",
            risk_level
        )

    with col3:
        st.metric(
            "Domain Age",
            scan["Domain Age"]
        )
        if scan["Age Status"] == "ok":
            st.caption(f"Registered {scan['Domain Created']}")
        elif scan["Age Note"]:
            st.caption(f"Not available: {scan['Age Note']}")

    st.progress(probability / 100)

    st.caption(
        "This percentage is the machine-learning model's estimate for the URL text only. "
        "The final verdict above also considers the trusted-domain check."
    )

    # ---------------- USER-FRIENDLY EXPLANATION ----------------

    st.divider()

    if verdict != "Trusted":

        st.markdown("## Why Should You Be Cautious?")

        st.write(
            "The scanner checks URL characteristics and uses a trained "
            "machine-learning model to identify potentially suspicious patterns."
        )

        if observations:

            st.markdown(
                f"**{len(observations)} URL characteristic(s) "
                "were flagged by our rule-based checks:**"
            )

            for index, (name, explanation) in enumerate(observations, start=1):

                with st.container(border=True):

                    st.markdown(f"### ⚠️ {index}. {name}")

                    st.write(explanation)

        else:

            st.info(
                "The current rule-based checks did not identify any of their "
                "listed warning signs. However, the machine-learning model "
                "can still identify suspicious patterns that these rules "
                "do not explicitly check."
            )

        st.caption(
            "Important: These observations are separate from the Random Forest "
            "model's prediction. They are not individual feature explanations "
            "of the model's decision."
        )

    else:

        st.markdown("## Why Is This Trusted?")
        st.write(
            "The registered domain matched the trusted list, and the address does not "
            "use tricks such as an embedded `user@` part, look-alike characters or a "
            "shared hosting platform where anyone can publish pages."
        )

    # ---------------- POSITIVE SECURITY SIGNALS ----------------

    st.divider()

    st.markdown("## Security Information")

    security_col1, security_col2 = st.columns(2)

    with security_col1:

        if features.get("is_https", 0) == 1:
            st.success(
                "🔒 HTTPS detected\n\n"
                "The URL uses an encrypted HTTPS connection. "
                "However, HTTPS does not prove that a website is trustworthy."
            )
        else:
            st.warning(
                "⚠️ HTTP connection\n\n"
                "The URL does not use HTTPS encryption."
            )

    with security_col2:

        if features.get("is_ip", 0) == 1:
            st.warning(
                "🌐 IP address detected\n\n"
                "The URL uses an IP address instead of a conventional domain."
            )
        else:
            st.info(
                "🌐 Conventional domain format\n\n"
                "The URL does not use a direct IP address as its hostname. "
                "This alone does not establish trustworthiness."
            )

    # ---------------- RECOMMENDED ACTION ----------------

    st.divider()

    st.markdown("## Recommended Action")

    if verdict == "Phishing":

        st.error(
            "**Exercise extreme caution.**\n\n"
            "- Do not enter passwords or payment details.\n"
            "- Do not download files from this link.\n"
            "- Verify the sender and website through an independent source.\n"
            "- Avoid proceeding if you cannot verify its legitimacy."
        )

    elif verdict == "Suspicious":

        st.warning(
            "**Review this link before using it.**\n\n"
            "- Check the domain name carefully.\n"
            "- Verify where the link came from.\n"
            "- Avoid submitting sensitive information until verified."
        )

    else:

        st.info(
            "**No strong phishing signal was found.**\n\n"
            "- Still verify the website's identity.\n"
            "- Be careful with unexpected links, even on well-known domains.\n"
            "- Never share sensitive information with an unverified website."
        )

    # ---------------- TECHNICAL ANALYSIS ----------------

    st.divider()

    with st.expander(
        "🔬 View Technical URL Analysis",
        expanded=False
    ):

        st.write(
            "The following numerical characteristics were extracted "
            "from the submitted URL and supplied to the machine-learning model."
        )

        for group, names in FEATURE_GROUPS.items():

            st.markdown(f"#### {group}")

            rows = [
                (name.replace("_", " ").title(), format_value(features[name]))
                for name in names
                if name in features
            ]

            st.dataframe(
                pd.DataFrame(
                    rows,
                    columns=["URL Characteristic", "Extracted Value"]
                ),
                use_container_width=True,
                hide_index=True
            )

    # ---------------- PDF REPORT ----------------

    st.divider()

    st.markdown("## Download Your Security Report")

    st.write(
        "Save a PDF containing the scan result, extracted URL features "
        "and rule-based observations."
    )

    report_button(
        scan,
        "📄 Download PDF Security Report",
        "latest_report"
    )


# ---------------- STATE AND NAVIGATION ----------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_scan", None)

st.sidebar.title("🛡️ URL-Phish")
st.sidebar.caption("AI-Powered Phishing Detection")
page = st.sidebar.radio("Navigation", PAGE_OPTIONS, key="navigation_page")
st.sidebar.divider()
st.sidebar.checkbox(
    "Check domain age", value=True, key="use_age",
    help="Sends only the domain name (never the full URL) to public RDAP registry "
         "servers to find its registration date. Turn off to work fully offline.")


# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    page_header("AI-POWERED CYBERSECURITY", "Security Overview",
                "Monitor model performance and detect potentially malicious URLs.")

    st.markdown("### Model Performance")
    st.caption(
        "Machine-learning model only, evaluated on a held-out, domain-separated test set")
    metric_columns = st.columns(4)
    for col, (label, (value, help_text)) in zip(metric_columns, METRICS.items()):
        with col:
            st.metric(label, value, help=help_text)
    st.divider()

    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("### How URL-Phish Works")
        card("01 · URL Feature Extraction",
             f"Extracts {N_NUMERIC} numerical characteristics such as length, entropy and suspicious keywords.")
        card("02 · NLP Pattern Analysis",
             "Character-level TF-IDF identifies suspicious patterns in URL strings.")
        card("03 · Random Forest Classification",
             "Combines both feature sets to estimate a phishing probability.")
        card("04 · Domain Trust Check and Verdict",
             "Known trusted domains are verified first; everything else is rated "
             "Low risk, Suspicious or Phishing from the model score, and very new "
             "domains (RDAP registration date) raise the verdict.")
    with right:
        st.markdown("### Detection Capabilities")
        card("🔍 URL Intelligence",
             "Examines URL structure, domain characteristics and suspicious terms.")
        card("🧠 AI Classification",
             "Uses a trained Random Forest model with TF-IDF features.")
        card("🛡️ Threat Awareness",
             "Helps identify deceptive URLs before users interact with them.")

    st.divider()
    st.markdown("### Ready to Check a URL?")
    st.write("Enter a website address to analyze its URL characteristics "
             "and estimate its phishing risk.")
    st.button("🛡️ Open URL Scanner", type="primary", on_click=go_to_scanner,
              use_container_width=True)
    st.caption("Predictions are estimates, not guarantees of website safety.")


# ---------------- SCANNER ----------------
elif page == "URL Scanner":
    page_header("THREAT INTELLIGENCE", "URL Security Scanner",
                "Analyze suspicious URLs using machine learning and NLP.")

    url = st.text_input(
        "Website URL", placeholder="https://example.com/login", key="scanner_url")
    st.caption("🔒 The website is never visited. The URL is analyzed as text; if "
               "'Check domain age' is on, only the domain name is sent to public "
               "registry (RDAP) servers. Include http:// or https:// for the most reliable result.")

    if st.button("🛡️ Analyze URL", type="primary", use_container_width=True):
        clean_url = url.strip()
        if not clean_url:
            st.warning("Please enter a URL before starting the analysis.")
        else:
            try:
                result = predict_url(
                    clean_url, check_age=st.session_state.get("use_age", True))
                record = {
                    "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "URL": clean_url,
                    "Prediction": result["prediction"],
                    "Verdict": result["verdict"],
                    "Verdict Reason": result["reason"],
                    "Phishing Probability": result["probability"],
                    "Domain Age": result["age"]["label"],
                    "Domain Created": result["age"]["created"] or "",
                    "Age Status": result["age"]["status"],
                    "Age Note": result["age"]["reason"],
                    "Risk Level": get_risk(result["probability"], result["verdict"])[0],
                    "Features": result["features"].copy(),
                    "Observations": get_indicators(result["features"]),
                }
                st.session_state.history.insert(0, record)
                st.session_state.last_scan = record
            except Exception as e:
                st.session_state.last_scan = None
                st.error(f"Analysis failed: {e}")

    if st.session_state.last_scan:
        show_scan_results(st.session_state.last_scan)


# ---------------- HISTORY ----------------
elif page == "Detection History":
    page_header("SCAN RECORDS", "Detection History",
                "Review previous URL scans and download individual reports.")

    if not st.session_state.history:
        st.info("No URLs have been analyzed yet.")
        st.button("Open URL Scanner", on_click=go_to_scanner)
    else:
        df = pd.DataFrame(st.session_state.history)
        total = len(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Scans", total)
        col2.metric("Phishing Detected", int(
            (df["Prediction"] == "Phishing").sum()))
        col3.metric("Suspicious", int(
            (df["Prediction"] == "Suspicious").sum()))
        col4.metric("Legitimate URLs", int(
            (df["Prediction"] == "Legitimate").sum()))
        st.divider()

        col1, col2, col3 = st.columns(3)
        search = col1.text_input("Search URL", key="history_search")
        prediction = col2.selectbox(
            "Prediction", ["All", "Phishing", "Suspicious", "Legitimate"])
        risk = col3.selectbox(
            "Risk Level", ["All", "Low", "Medium", "High", "Critical"])

        if search:
            df = df[df["URL"].str.contains(
                search, case=False, na=False, regex=False)]
        if prediction != "All":
            df = df[df["Prediction"] == prediction]
        if risk != "All":
            df = df[df["Risk Level"] == risk]

        st.dataframe(df[["Date and Time", "URL", "Verdict", "Phishing Probability", "Risk Level"]],
                     use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(df)} of {total} scan records.")
        st.divider()

        if df.empty:
            st.info("No scans match the selected filters.")
        else:
            selected = st.selectbox(
                "Select a scan to download", df.index.tolist(),
                format_func=lambda i: f'{df.loc[i, "URL"][:65]} | {df.loc[i, "Verdict"]} | {df.loc[i, "Date and Time"]}')
            report_button(
                st.session_state.history[selected], "📄 Download Selected Report", "history_report")

        st.button("🗑️ Clear All Detection History", on_click=clear_history)


# ---------------- ABOUT ----------------
elif page == "About Model":
    page_header("SYSTEM INFORMATION", "About URL-Phish",
                "Understand the model architecture, datasets and detection methodology.")
    dataset_line = f"{DATASET_TOTAL:,} unique URLs" if DATASET_TOTAL else "see model_info.json"
    st.markdown(f"""
URL-Phish is an AI-based phishing website detection system.

**Techniques:** URL feature engineering, NLP (TF-IDF), Random Forest classification, trusted-domain verification, domain-age (RDAP) check

**Dataset:** Combined URL-Phish V2 and PhiUSIIL datasets

**Dataset size:** {dataset_line}

**Feature engineering:** {N_NUMERIC} numerical URL features + {N_TFIDF:,} character-level TF-IDF features

**Validation strategy:** Stratified group split based on registered domains (train / validation / test)

**Verdicts:** Trusted, Low risk, Suspicious, Phishing. The model score decides the last three;
the decision threshold was tuned on the validation set.

The model evaluates URL text only. It does not visit websites.
""")
    st.markdown("**Model evaluation (held-out test set):**\n" +
                "\n".join(f"- {k}: {v[0]}" for k, v in METRICS.items()))
