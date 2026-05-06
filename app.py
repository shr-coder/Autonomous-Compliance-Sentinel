"""
Autonomous Compliance Sentinel
Run: python -m streamlit run app.py
"""
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import logging
import re
import shutil

# -----------------------------
# Model metadata (for governance transparency)
# -----------------------------

MODEL_METADATA = {
    "model_name": "TF-IDF + Logistic Regression",
    "training_dataset": "Synthetic project proposals + Jira dataset",
    "purpose": "Detect ethical risk signals in internal project proposals",
    "known_limitations": [
        "Synthetic dataset bias possible",
        "Contextual nuance may be missed",
        "Human review required for final decisions"
    ]
}

# -----------------------------
# Paths
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logistic_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
DEFAULT_DATA_PATH = BASE_DIR / "data" / "proposals_preprocessed.csv"
LOGS_DIR = BASE_DIR / "data" / "logs"
DECISIONS_LOG_PATH = LOGS_DIR / "compliance_decisions_log.csv"
ANALYZED_LOG_PATH = LOGS_DIR / "analyzed_records_log.csv"
AGENT_ALERTS_LOG_PATH = LOGS_DIR / "agent_alerts_log.csv"
LOG_ARCHIVE_DIR = LOGS_DIR / "log_archive"
LOG_AUDIT_TRAIL_PATH = LOGS_DIR / "log_admin_audit_trail.csv"

# Ensure log directory exists before any read/write operations.
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=BASE_DIR / "app.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# -----------------------------
# Load model
# -----------------------------

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
except (FileNotFoundError, IOError) as exc:
    logging.error("Error loading model or vectorizer: %s", exc)
    st.error("Error loading model. Please contact the system administrator.")
    st.stop()

# -----------------------------
# Risk Thresholds (Policy Layer)
# -----------------------------

LOW_RISK_THRESHOLD = 0.4
REVIEW_THRESHOLD = 0.6
HIGH_RISK_THRESHOLD = 0.8


def calibrate_thresholds(probabilities, low_default=0.4, review_default=0.6, high_default=0.8):

    if len(probabilities) < 20:
        return low_default, review_default, high_default

    # Quantile-based calibration gives better category spread on unseen upload domains.
    review_t = float(probabilities.quantile(0.70))
    high_t = float(probabilities.quantile(0.95))

    review_t = min(max(review_t, 0.25), 0.85)
    high_t = min(max(high_t, review_t + 0.05), 0.95)

    low_t = min(low_default, max(0.15, review_t - 0.15))

    return low_t, review_t, high_t

def risk_category(score):

    if score >= HIGH_RISK_THRESHOLD:
        return "High Risk"

    elif score >= REVIEW_THRESHOLD:
        return "Moderate Risk"

    else:
        return "Low Risk"

def compliance_policy(score):

    if score < LOW_RISK_THRESHOLD:
        return "Auto Approve"

    elif score < HIGH_RISK_THRESHOLD:
        return "Human Review Required"

    else:
        return "Escalate to Compliance"


# -----------------------------
# Risk Escalation Protocol
# -----------------------------

def escalation_protocol(score):

    if score >= 0.9:
        severity = "Critical Incident"
        action = "Immediate escalation to governance board"

    elif score >= 0.8:
        severity = "High Risk Incident"
        action = "Escalate to compliance officer"

    elif score >= 0.6:
        severity = "Moderate Risk"
        action = "Manual compliance review required"

    else:
        severity = "No Incident"
        action = "No escalation required"

    return severity, action


def append_decision_log(row_idx, row_data, decision, decision_time, text_col):

    decision_map = {
        "approve": "Approved",
        "reject": "Rejected",
    }
    normalized_decision = decision_map.get(str(decision).strip().lower(), str(decision).strip())

    decision_entry = {
        "record_id": row_idx,
        "proposals": row_data.get(text_col, ""),
        "decision": normalized_decision,
        "decision_timestamp": decision_time,
        "risk_score": row_data.get("risk_score", ""),
        "risk_level": row_data.get("risk_level", ""),
        "recommended_action": row_data.get("recommended_action", ""),
        "project_group": row_data.get("project_group", ""),
        "label": row_data.get("label", ""),
    }

    decision_df = pd.DataFrame([decision_entry])

    try:
        if DECISIONS_LOG_PATH.exists():
            decision_df.to_csv(DECISIONS_LOG_PATH, mode="a", header=False, index=False)
        else:
            decision_df.to_csv(DECISIONS_LOG_PATH, index=False)
    except (FileNotFoundError, IOError, PermissionError) as exc:
        logging.error("Error appending to decisions log: %s", exc)
        st.error("Error saving decision log. Please contact the system administrator.")


def normalize_decision_value(value):

    value_map = {
        "approve": "Approved",
        "approved": "Approved",
        "reject": "Rejected",
        "rejected": "Rejected",
        "pending": "Pending",
    }
    clean_value = str(value).strip().lower()
    return value_map.get(clean_value, str(value).strip())


def append_analyzed_log(text, result):

    analyzed_entry = {
        "text": text,
        "risk_score": result.get("risk_score", ""),
        "risk_level": result.get("risk_level", ""),
        "priority": result.get("priority", ""),
        "recommendation": result.get("recommendation", ""),
        "analyzed_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    analyzed_df = pd.DataFrame([analyzed_entry])
    try:
        if ANALYZED_LOG_PATH.exists():
            analyzed_df.to_csv(ANALYZED_LOG_PATH, mode="a", header=False, index=False)
        else:
            analyzed_df.to_csv(ANALYZED_LOG_PATH, index=False)
    except (FileNotFoundError, IOError, PermissionError) as exc:
        logging.error("Error appending to analyzed log: %s", exc)
        st.error("Error saving analyzed record log. Please contact the system administrator.")


def prettify_columns(dataframe):
    pretty_map = {col: col.replace("_", " ").strip().title() for col in dataframe.columns}
    if "clean_text" in pretty_map:
        pretty_map["clean_text"] = "Proposal"
    if "eu_ai_act_category" in pretty_map:
        pretty_map["eu_ai_act_category"] = "EU AI Act Category"

    renamed_df = dataframe.rename(columns=pretty_map).copy()

    # Streamlit/pyarrow requires unique column names.
    seen = {}
    unique_cols = []
    for col in renamed_df.columns:
        count = seen.get(col, 0) + 1
        seen[col] = count
        unique_cols.append(col if count == 1 else f"{col} ({count})")

    renamed_df.columns = unique_cols
    return renamed_df


def append_admin_audit(entry):
    audit_df = pd.DataFrame([entry])
    try:
        if LOG_AUDIT_TRAIL_PATH.exists():
            audit_df.to_csv(LOG_AUDIT_TRAIL_PATH, mode="a", header=False, index=False)
        else:
            audit_df.to_csv(LOG_AUDIT_TRAIL_PATH, index=False)
    except (FileNotFoundError, IOError, PermissionError) as exc:
        logging.error("Error writing admin audit trail: %s", exc)
        st.error("Unable to write admin audit trail.")


def archive_log_file(log_path, log_label, initiated_by="system", reason="manual rotation"):
    try:
        if log_path.exists():
            LOG_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            archived_name = f"{log_path.stem}_{ts}{log_path.suffix}"
            archived_path = LOG_ARCHIVE_DIR / archived_name
            shutil.move(str(log_path), str(archived_path))

            append_admin_audit(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "action": "archive_log",
                    "target_log": log_path.name,
                    "archived_to": archived_path.name,
                    "initiated_by": initiated_by,
                    "reason": reason,
                    "approval_confirmed": True,
                    "status": "completed",
                }
            )
            st.success(f"{log_label} archived to {archived_path.name}.")
        else:
            st.info(f"{log_label} does not exist.")
    except (FileNotFoundError, PermissionError, OSError) as exc:
        logging.error("Error archiving %s: %s", log_label, exc)
        st.error(f"Unable to archive {log_label}. Please check file permissions.")


def submit_deletion_request(log_path, requested_by, reason, approver, approval_confirmed):
    append_admin_audit(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "request_log_deletion",
            "target_log": log_path.name,
            "archived_to": "",
            "initiated_by": requested_by,
            "reason": reason,
            "approver": approver,
            "approval_confirmed": bool(approval_confirmed),
            "status": "requested",
        }
    )

# -----------------------------
# Page config
# -----------------------------

st.set_page_config(
    page_title="Autonomous Compliance Sentinel",
    layout="wide"
)

st.title("Autonomous Compliance Sentinel")

st.caption(
"Decision-support governance system for identifying potential ethical and compliance risks in organizational records."
)

st.markdown(
    """
This system analyzes internal project proposals to surface potential governance risks,
including surveillance, profiling, and misuse of personal data.

The model provides risk signals and recommendations; final decisions remain with
human compliance officers.
"""
)

# -----------------------------
# Load data
# -----------------------------

try:
    uploaded_file = st.file_uploader("Upload records CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        source_data_path = None
    else:
        df = pd.read_csv(DEFAULT_DATA_PATH)
        source_data_path = DEFAULT_DATA_PATH
except (FileNotFoundError, IOError, pd.errors.ParserError) as exc:
    logging.error("Error loading data: %s", exc)
    st.error("Error loading data. Please check the file path or format.")
    st.stop()

# Normalize incoming column names for consistent downstream references.
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(r"[^0-9a-zA-Z]+", "_", regex=True)
    .str.strip("_")
)

column_lookup = {
    col.strip().lower().replace(" ", "_"): col for col in df.columns
}

preferred_text_keys = [
    "clean_text",
    "proposal",
    "proposals",
    "text",
    "response",
    "instruction",
    "project_description",
    "summary",
]
text_column = None

for key in preferred_text_keys:
    if key in column_lookup:
        text_column = column_lookup[key]
        break

if text_column is None:
    # Fallback to the object/text-like column with the longest average text.
    object_cols = [col for col in df.columns if df[col].dtype == "object"]
    if object_cols:
        avg_text_lengths = {
            col: df[col].fillna("").astype(str).str.len().mean() for col in object_cols
        }
        text_column = max(avg_text_lengths, key=avg_text_lengths.get)
    else:
        logging.error(
            "No usable text column found. Expected one of: clean_text, proposal, "
            "proposals, text, response, instruction."
        )
        st.error(
            "No usable text column found. Expected one of: clean_text, proposal, proposals, text, response, instruction."
        )
        st.stop()

st.caption(f"Using text column: {text_column}")

df = df.drop(columns=["risk_score","risk_level"], errors="ignore")

# Keep persistent human review metadata columns available.
if "compliance_decision" not in df.columns:
    df["compliance_decision"] = "Pending"
else:
    df["compliance_decision"] = df["compliance_decision"].fillna("Pending").apply(normalize_decision_value)

if "decision_timestamp" not in df.columns:
    df["decision_timestamp"] = ""

st.sidebar.subheader("Data Governance")
st.sidebar.write("Total records:", len(df))

def is_mismatch(row):
    ai = str(row["recommended_action"]).lower()
    human = str(row["compliance_decision"]).lower()

    if "approve" in ai and human == "rejected":
        return True
    if "review" in ai and human == "approved":
        return True
    if "escalate" in ai and human == "approved":
        return True

    return False
# -----------------------------
# Risk scoring
# -----------------------------

try:
    X = vectorizer.transform(df[text_column])
    probs = model.predict_proba(X)[:, 1]

    if uploaded_file is not None:
        LOW_RISK_THRESHOLD, REVIEW_THRESHOLD, HIGH_RISK_THRESHOLD = calibrate_thresholds(
            pd.Series(probs),
            low_default=LOW_RISK_THRESHOLD,
            review_default=REVIEW_THRESHOLD,
            high_default=HIGH_RISK_THRESHOLD,
        )

    df["risk_score"] = probs
    df["risk_level"] = df["risk_score"].apply(risk_category)
    df["recommended_action"] = df["risk_score"].apply(compliance_policy)
    df["decision_mismatch"] = df.apply(is_mismatch, axis=1)

    avg_risk = float(df["risk_score"].mean()) if len(df) else 0.0
    drift_warning = avg_risk > 0.7
except Exception as exc:
    logging.error("Error during risk scoring: %s", exc)
    st.error("Error during risk scoring. Please contact the system administrator.")
    st.stop()

if uploaded_file is not None:
    st.caption(
        f"Auto-calibrated thresholds for upload - low<{LOW_RISK_THRESHOLD:.2f}, "
        f"moderate>={REVIEW_THRESHOLD:.2f}, high>={HIGH_RISK_THRESHOLD:.2f}"
    )
else:
    st.caption(
        f"Default thresholds - low<{LOW_RISK_THRESHOLD:.2f}, "
        f"moderate>={REVIEW_THRESHOLD:.2f}, high>={HIGH_RISK_THRESHOLD:.2f}"
    )

def compliance_agent(text):
    try:
        vec = vectorizer.transform([text])
        risk_score = model.predict_proba(vec)[0][1]
        severity, escalation_action = escalation_protocol(risk_score)

        risk = risk_category(risk_score)

        if risk_score >= 0.8:
            recommendation = "Escalate to compliance officer and conduct risk impact assessment"
            priority = "High"
        elif risk_score >= 0.6:
            recommendation = "Manual review required before approval"
            priority = "Medium"
        else:
            recommendation = "Safe for automatic approval"
            priority = "Low"

        red_flags = detect_red_flags(text)

        return {
            "risk_score": risk_score,
            "risk_level": risk,
            "priority": priority,
            "recommendation": recommendation,
            "red_flags": red_flags,
            "eu_ai_act_category": eu_ai_act_classification(text),
            "incident_severity": severity,
            "escalation_action": escalation_action,
        }
    except Exception as exc:
        logging.error("Error in compliance_agent: %s", exc)
        return {
            "risk_score": 0.0,
            "risk_level": "Unknown",
            "priority": "Unknown",
            "recommendation": "Error during analysis",
            "red_flags": [],
            "eu_ai_act_category": "Unknown",
            "incident_severity": "Unknown",
            "escalation_action": "Escalation unavailable due to analysis error",
        }
# -----------------------------
# EU AI Act classification
# -----------------------------

def eu_ai_act_classification(text):

    text = str(text).lower()
    high_risk_keywords = [
        "emotion",
        "emotion recognition",
        "biometric",
        "face recognition",
        "surveillance",
        "employee monitoring"
    ]
    if any(k in text for k in high_risk_keywords):
        return "High-Risk AI System"
    if any(word in text for word in ["chatbot", "assistant", "automation"]):
        return "Limited Risk AI System"
    return "Minimal Risk AI System"
# -----------------------------
# Ethical red flag detection
# -----------------------------

ETHICAL_RED_FLAGS = [
    "emotion",
    "emotion recognition",
    "biometric",
    "surveillance",
    "tracking",
    "face recognition",
    "employee monitoring",
    "profiling",
    "personal data",
    "behavior monitoring",
    "location tracking"
]

def detect_red_flags(text):
    text = str(text).lower()
    flags = []
    if "emotion" in text or "emotion recognition" in text:
        flags.append("Emotion recognition system")
    if "employee monitoring" in text:
        flags.append("Employee monitoring")
    if "biometric" in text or "face recognition" in text:
        flags.append("Potential biometric analysis")
    if "surveillance" in text:
        flags.append("Workplace monitoring")
    # Add original keyword matches for completeness
    for kw in ETHICAL_RED_FLAGS:
        if kw in text and kw not in flags:
            flags.append(kw)
    return flags

def build_headline(text, max_len=90):

    if pd.isna(text):
        return "Untitled record"

    raw_text = str(text).strip()
    if not raw_text:
        return "Untitled record"

    first_sentence = raw_text.split(".")[0].strip()
    headline = first_sentence if first_sentence else raw_text

    if len(headline) > max_len:
        headline = headline[:max_len].rstrip() + "..."

    return headline
# -----------------------------
# Tabs
# -----------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
"Overview Dashboard",
"Risk Analysis",
"Text Analyzer",
"Compliance Decisions",
"Logs"
])

# =====================================================
# TAB 1 — DASHBOARD
# =====================================================
st.sidebar.header("Model Governance")

st.sidebar.subheader("System Status")
st.sidebar.success("Model Loaded")
st.sidebar.success("Vectorizer Loaded")
st.sidebar.success("Monitoring Active")

st.sidebar.subheader("Governance Mode")
st.sidebar.info("Responsible AI Governance Mode")
st.sidebar.info("Human-in-the-Loop Enabled")

st.sidebar.write("Model:", MODEL_METADATA["model_name"])
st.sidebar.write("Purpose:", MODEL_METADATA["purpose"])

st.sidebar.subheader("Known Limitations")

for item in MODEL_METADATA["known_limitations"]:
    st.sidebar.write("-", item)

with tab1:

    st.header("Company Risk Overview")

    total = len(df)
    high = (df["risk_level"]=="High Risk").sum()
    moderate = (df["risk_level"]=="Moderate Risk").sum()
    low = (df["risk_level"]=="Low Risk").sum()

    mismatch_mask = df.apply(is_mismatch, axis=1)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", total)
    col2.metric("High Risk", high)
    col3.metric("Moderate Risk", moderate)
    col4.metric("Low Risk", low)
    if high > 0:
        st.warning(f"{high} records require immediate compliance review")

    if drift_warning:
        st.warning("Potential data drift detected: unusually high average risk scores.")

    st.subheader("Risk Distribution")

    counts = df["risk_level"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(width=0.4)
    )

    ax.set_title("Risk Distribution")
    ax.set_aspect("equal")
    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    st.subheader("Top 10 Highest Risk Records")

    top_risk = df.sort_values("risk_score", ascending=False).head(10)

    st.dataframe(prettify_columns(top_risk))

    st.subheader("Latest Autonomous Alerts")
    if uploaded_file is not None:
        upload_alerts_df = df[df["risk_level"] == "High Risk"].copy()
        if upload_alerts_df.empty:
            st.info("No high-risk alerts found in the uploaded file.")
        else:
            upload_alerts_view = pd.DataFrame(
                {
                    "headline": upload_alerts_df[text_column].apply(build_headline),
                    "risk_score": upload_alerts_df["risk_score"].round(3),
                    "risk_level": upload_alerts_df["risk_level"],
                    "eu_ai_act_category": upload_alerts_df[text_column].apply(eu_ai_act_classification),
                    "red_flags": upload_alerts_df[text_column].apply(
                        lambda text: ", ".join(detect_red_flags(text)) or "None"
                    ),
                    "recommended_action": upload_alerts_df["recommended_action"],
                }
            )
            st.caption("Showing live alerts from uploaded file (session-only).")
            st.dataframe(prettify_columns(upload_alerts_view.head(5)), use_container_width=True)
    else:
        if AGENT_ALERTS_LOG_PATH.exists():
            try:
                alerts_log_df = pd.read_csv(AGENT_ALERTS_LOG_PATH)
                st.dataframe(prettify_columns(alerts_log_df.tail(5)), use_container_width=True)
            except (FileNotFoundError, IOError, pd.errors.ParserError) as exc:
                logging.error("Error reading agent alerts log: %s", exc)
                st.info("No autonomous alerts found yet. Run agent_monitor.py to generate alerts.")
        else:
            st.info("No autonomous alerts found yet. Run agent_monitor.py to generate alerts.")


# =====================================================
# TAB 2 — RISK ANALYSIS
# =====================================================

with tab2:

    st.header("Full Risk Analysis")

    def highlight_risk(row):

        if row["Risk Level"] == "High Risk":
            return ["background-color:#FF0000;color:#FFFFFF"] * len(row)

        if row["Risk Level"] == "Moderate Risk":
            return ["background-color:#FFFF00;color:#000000"] * len(row)

        return [""] * len(row)

    risk_view_df = pd.DataFrame({
        "record_id": df.index,
        "clean_text": df[text_column],
        "risk_score": df["risk_score"],
        "risk_level": df["risk_level"],
        "recommended_action": df["recommended_action"],
        "compliance_decision": df["compliance_decision"],
    })

    st.subheader("Filters")
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    available_risk_levels = sorted(risk_view_df["risk_level"].dropna().unique().tolist())
    selected_risk_levels = filter_col1.multiselect(
        "Risk Level",
        options=available_risk_levels,
    )

    available_decisions = sorted(risk_view_df["compliance_decision"].dropna().unique().tolist())
    selected_decisions = filter_col2.multiselect(
        "Compliance Decision",
        options=available_decisions,
    )

    min_score = float(risk_view_df["risk_score"].min()) if len(risk_view_df) else 0.0
    max_score = float(risk_view_df["risk_score"].max()) if len(risk_view_df) else 1.0
    selected_score_range = filter_col3.slider(
        "Risk Score Range",
        min_value=0.0,
        max_value=1.0,
        value=(round(min_score, 3), round(max_score, 3)),
        step=0.01,
    )

    search_query = st.text_input("Search Text")

    filtered_df = risk_view_df.copy()

    if selected_risk_levels:
        filtered_df = filtered_df[filtered_df["risk_level"].isin(selected_risk_levels)]
    if selected_decisions:
        filtered_df = filtered_df[filtered_df["compliance_decision"].isin(selected_decisions)]

    filtered_df = filtered_df[
        (filtered_df["risk_score"] >= selected_score_range[0]) &
        (filtered_df["risk_score"] <= selected_score_range[1])
    ]

    if search_query.strip():
        filtered_df = filtered_df[
            filtered_df["clean_text"].fillna("").astype(str).str.contains(search_query, case=False, regex=False)
        ]


    total_filtered = len(filtered_df)

    approved_count = int((filtered_df["compliance_decision"] == "Approved").sum())
    rejected_count = int((filtered_df["compliance_decision"] == "Rejected").sum())
    pending_count = int((filtered_df["compliance_decision"] == "Pending").sum())

    high_pct = filtered_df["risk_level"].eq("High Risk").mean() * 100 if total_filtered else 0

    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    kpi_col1.metric("Filtered Records", total_filtered)
    kpi_col2.metric("High Risk %", f"{high_pct:.1f}%")
    kpi_col3.metric("Approved", approved_count)
    kpi_col4.metric("Rejected", rejected_count)
    kpi_col5.metric("Pending", pending_count)

    st.download_button(
        label="Download Filtered Risk Analysis",
        data=filtered_df.to_csv(index=False),
        file_name="filtered_risk_analysis.csv",
        mime="text/csv",
    )

    st.subheader("Filtered Risk Table")
    styled = prettify_columns(filtered_df).style.apply(highlight_risk, axis=1)
    st.dataframe(styled, use_container_width=True)

    # -----------------------------
    # Ethical themes
    # -----------------------------

    st.subheader("Ethical Risk Themes")

    theme_patterns = {
        "surveillance": [r"surveill", r"watch", r"observe", r"monitor"],
        "tracking": [r"track", r"trace", r"location", r"history"],
        "monitoring": [r"monitor", r"screen", r"audit", r"log"],
        "biometric": [r"biometric", r"face", r"fingerprint", r"iris", r"voiceprint"],
        "personal data": [r"personal data", r"pii", r"identity", r"profile", r"user data"],
        "behavior": [r"behavior", r"behaviour", r"pattern", r"activity", r"engagement"],
        "emotion detection": [r"emotion", r"sentiment", r"mood", r"affect"]
    }

    theme_rows = []
    text_series = filtered_df["clean_text"].fillna("").astype(str)

    for theme, variants in theme_patterns.items():
        regex = "|".join(variants)
        contains_mask = text_series.str.contains(regex, case=False, regex=True)

        record_hits = int(contains_mask.sum())
        theme_rows.append({
            "Risk Theme": theme,
            "Matched Records": record_hits
        })

    theme_df = pd.DataFrame(theme_rows).sort_values("Matched Records", ascending=False)

    st.dataframe(theme_df)

# =====================================================
# TAB 3 — TEXT ANALYZER
# =====================================================

with tab3:

    st.header("Analyze New Record")

    text = st.text_area("Enter Text")

    if st.button("Analyze Text"):

        if not str(text).strip():
            st.warning("Please enter text before analysis.")
        else:
            try:
                result = compliance_agent(text)

                if result["risk_level"] == "High Risk":
                    st.error("Automatic escalation triggered")
                    append_decision_log(
                        -1,
                        {
                            "clean_text": text,
                            "risk_score": result["risk_score"],
                            "risk_level": result["risk_level"],
                            "recommended_action": result["recommendation"],
                        },
                        "Escalated",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "clean_text",
                    )
                    st.info("Incident logged for compliance review")

                append_analyzed_log(text=text, result=result)

                risk = result["risk_level"]
                recommendation = result["recommendation"]

                st.metric("Risk Score", round(result["risk_score"], 3))

                st.write("Risk Level:", result["risk_level"])
                st.write("Priority:", result["priority"])


                if risk == "High Risk":
                    st.error("High Ethical Risk")
                elif risk == "Moderate Risk":
                    st.warning("Moderate Risk")
                else:
                    st.success("Low Risk")

                st.subheader("Governance Escalation Protocol")
                st.write("Incident Severity:", result["incident_severity"])

                if result["incident_severity"] == "Critical Incident":
                    st.error("Immediate escalation required")
                elif result["incident_severity"] == "High Risk Incident":
                    st.warning("Compliance escalation triggered")

                st.info(result["escalation_action"])

                if result["risk_level"] == "High Risk":

                    st.error("Compliance Agent Alert: High-risk record detected")
                st.write("Suggested mitigation steps:")
                st.write("- Conduct privacy impact assessment")
                st.write("- Review GDPR implications")
                st.write("- Escalate to governance committee")
                st.caption(f"Analyzed record saved to: {ANALYZED_LOG_PATH.name}")
                st.subheader("Regulatory Classification")
                st.write("EU AI Act Category:", result["eu_ai_act_category"])

                st.subheader("Detected Ethical Red Flags")

                if result["red_flags"]:
                    for flag in result["red_flags"]:
                        st.warning(flag)
                else:
                    st.success("No explicit ethical red flags detected")
                st.metric("Confidence Level", f"{result['risk_score']*100:.1f}%")
                if result["risk_score"] > 0.8:
                    st.caption("High confidence prediction based on strong ethical risk indicators.")
                elif result["risk_score"] > 0.6:
                    st.caption("Moderate confidence prediction. Human review recommended.")
                else:
                    st.caption("Low ethical risk indicators detected.")
                st.subheader("Agent Reasoning")

                st.write(
                    "The compliance agent evaluates ethical risk signals using a trained "
                    "machine learning model and applies governance thresholds to determine "
                    "required human oversight."
                )

                st.subheader("Key Risk Indicators (Model)")
                if hasattr(vectorizer, "get_feature_names_out") and hasattr(model, "coef_"):
                    transformed = vectorizer.transform([text])
                    if hasattr(transformed, "toarray"):
                        vec = transformed.toarray()[0]
                        feature_names = vectorizer.get_feature_names_out()
                        coefs = model.coef_[0]
                        important_words = []
                        for idx, value in enumerate(vec):
                            if value > 0 and idx < len(feature_names) and idx < len(coefs):
                                weight = float(coefs[idx] * value)
                                important_words.append((feature_names[idx], weight))
                        important_words = sorted(
                            important_words,
                            key=lambda x: abs(x[1]),
                            reverse=True,
                        )[:5]
                        if important_words:
                            for word, weight in important_words:
                                st.write(f"{word} → {round(weight, 3)}")
                        else:
                            st.info("No token-level indicators were found for this text.")
                    else:
                        st.info("Token-level explanation is not available for the active vectorizer.")
                else:
                    st.info("Model coefficients are unavailable for token-level explanation.")
                st.subheader("Ethical Red Flags (Policy Detection)")
                detected_flags = detect_red_flags(text)
                if detected_flags:
                    for flag in detected_flags:
                        st.warning(flag)
                else:
                    st.success("No explicit ethical red flags detected")
            except Exception as exc:
                logging.error("Error in text analysis: %s", exc)
                st.error("Error during text analysis. Please contact the system administrator.")
# =====================================================
# TAB 4 — COMPLIANCE DECISIONS
# =====================================================

with tab4:

    st.header("Compliance Officer Decision Panel")

    selected_id = int(
        st.number_input(
            "Select Record ID",
            min_value=0,
            max_value=max(len(df) - 1, 0),
            value=0,
            step=1
        )
    )
    proposal_row = df.iloc[selected_id]

    st.write("Risk Score:", round(proposal_row["risk_score"],3))
    st.write("Risk Level:", proposal_row["risk_level"])

    st.info(f"AI Recommended Action: {proposal_row['recommended_action']}")
    st.write("Current Decision:", proposal_row.get("compliance_decision", "Pending"))

    with st.expander("Read Text"):
        st.write(proposal_row[text_column])

    if st.button("Read with Compliance Agent"):
        try:
            read_result = compliance_agent(proposal_row[text_column])
            st.write("Agent Risk Score:", round(read_result["risk_score"], 3))
            st.write("Agent Risk Level:", read_result["risk_level"])
            st.write("Agent Priority:", read_result["priority"])
            st.write("EU AI Act Category:", read_result["eu_ai_act_category"])
            if read_result.get("red_flags"):
                st.write("Detected Ethical Red Flags:", ", ".join(read_result["red_flags"]))
            else:
                st.write("Detected Ethical Red Flags: None")
            st.info(read_result["recommendation"])
        except Exception as exc:
            logging.error("Error in compliance agent read: %s", exc)
            st.error("Error during compliance agent read. Please contact the system administrator.")

    decision = st.selectbox(
        "Final Human Decision",
        ["Approve","Reject"]
    )

    if st.button("Submit Decision"):
        try:
            row_idx = int(selected_id)
            decision_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            selected_row = df.iloc[row_idx].copy()

            normalized_decision = normalize_decision_value(decision)
            df.at[row_idx, "compliance_decision"] = normalized_decision
            df["decision_mismatch"] = df.apply(is_mismatch, axis=1)
            df.at[row_idx, "decision_timestamp"] = decision_time

            append_decision_log(
                row_idx=row_idx,
                row_data=selected_row,
                decision=decision,
                decision_time=decision_time,
                text_col=text_column,
            )

            if source_data_path is not None:
                df.to_csv(source_data_path, index=False)
                st.success(
                    f"Decision saved to {source_data_path.name} for record {row_idx}: {normalized_decision}"
                )
                st.rerun()
            else:
                st.warning(
                    "Decision updated in current session. Uploads do not have a writable file path, so export the updated table below."
                )

                st.download_button(
                    label="Download Updated CSV",
                    data=df.to_csv(index=False),
                    file_name="proposals_preprocessed_updated.csv",
                    mime="text/csv",
                )

            st.success(
                f"Decision recorded for record {row_idx}: {normalized_decision}. Log updated at {DECISIONS_LOG_PATH.name}."
            )
        except Exception as exc:
            logging.error("Error in submitting decision: %s", exc)
            st.error("Error in submitting decision. Please contact the system administrator.")

# =====================================================
# TAB 5 - LOGS
# =====================================================

with tab5:

    st.header("Logs")

    st.subheader("Log Management")
    manage_col1, manage_col2, manage_col3 = st.columns(3)

    if manage_col1.button("Refresh Logs"):
        st.rerun()

    if manage_col2.button("Archive Compliance Decisions Log"):
        archive_log_file(
            DECISIONS_LOG_PATH,
            "Compliance Decisions Log",
            initiated_by="ui_operator",
            reason="manual archive from dashboard",
        )

    if manage_col3.button("Archive Analyzed Records Log"):
        archive_log_file(
            ANALYZED_LOG_PATH,
            "Analyzed Records Log",
            initiated_by="ui_operator",
            reason="manual archive from dashboard",
        )

    st.caption(
        "Logs are append-only by default. Use archive actions to rotate files; deletion follows admin approval workflow with audit trace."
    )

    with st.expander("Admin Deletion Workflow (Approval + Audit)"):
        st.warning("Direct deletion is disabled in this dashboard. Submit a deletion request for controlled admin handling.")

        requested_by = st.text_input("Requested By")
        approver = st.text_input("Approver Name")
        reason_code = st.selectbox(
            "Reason Code",
            [
                "Retention policy expiration",
                "Legal hold release",
                "Duplicate/corrupt log",
                "Other approved governance reason",
            ],
        )
        extra_reason = st.text_input("Additional Reason Details")
        approval_confirmed = st.checkbox("I confirm formal approval has been granted.")

        target_label = st.selectbox(
            "Target Log",
            [
                "Compliance Decisions Log",
                "Analyzed Records Log",
            ],
        )

        target_map = {
            "Compliance Decisions Log": DECISIONS_LOG_PATH,
            "Analyzed Records Log": ANALYZED_LOG_PATH,
        }
        target_path = target_map[target_label]

        if st.button("Submit Deletion Request"):
            if not requested_by.strip() or not approver.strip() or not approval_confirmed:
                st.error("Requested By, Approver Name, and approval confirmation are required.")
            else:
                full_reason = reason_code if not extra_reason.strip() else f"{reason_code}: {extra_reason.strip()}"
                submit_deletion_request(
                    log_path=target_path,
                    requested_by=requested_by.strip(),
                    reason=full_reason,
                    approver=approver.strip(),
                    approval_confirmed=approval_confirmed,
                )
                st.success("Deletion request submitted and recorded in audit trail.")

    st.subheader("Compliance Decisions Log")
    if DECISIONS_LOG_PATH.exists():
        try:
            decisions_log_df = pd.read_csv(DECISIONS_LOG_PATH)
            st.dataframe(prettify_columns(decisions_log_df.tail(200)))
            st.download_button(
                label="Download Compliance Decisions Log",
                data=decisions_log_df.to_csv(index=False),
                file_name=DECISIONS_LOG_PATH.name,
                mime="text/csv",
            )
        except (FileNotFoundError, IOError, pd.errors.ParserError) as exc:
            logging.error("Error reading decisions log: %s", exc)
            st.info("No compliance decisions log found yet.")
    else:
        st.info("No compliance decisions log found yet.")

    st.subheader("Analyzed Records Log")
    if ANALYZED_LOG_PATH.exists():
        try:
            analyzed_log_df = pd.read_csv(ANALYZED_LOG_PATH)
            st.dataframe(prettify_columns(analyzed_log_df.tail(200)))
            st.download_button(
                label="Download Analyzed Records Log",
                data=analyzed_log_df.to_csv(index=False),
                file_name=ANALYZED_LOG_PATH.name,
                mime="text/csv",
            )
        except (FileNotFoundError, IOError, pd.errors.ParserError) as exc:
            logging.error("Error reading analyzed records log: %s", exc)
            st.info("No analyzed records log found yet.")
    else:
        st.info("No analyzed records log found yet.")