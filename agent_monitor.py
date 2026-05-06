"""
Run monitor: python agent_monitor.py
Example with custom input: python agent_monitor.py --input data/proposals_preprocessed.csv --output data/logs/agent_alerts_log.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logistic_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
DEFAULT_DATA_PATH = BASE_DIR / "data" / "proposals_preprocessed.csv"
DEFAULT_ALERTS_LOG_PATH = BASE_DIR / "data" / "logs" / "agent_alerts_log.csv"

LOW_RISK_THRESHOLD = 0.4
REVIEW_THRESHOLD = 0.6
HIGH_RISK_THRESHOLD = 0.8

ETHICAL_RED_FLAGS = [
    "surveillance",
    "tracking",
    "biometric",
    "emotion detection",
    "profiling",
    "personal data",
    "behavior monitoring",
    "location tracking",
]


def calibrate_thresholds(
    probabilities: pd.Series,
    low_default: float = 0.4,
    review_default: float = 0.6,
    high_default: float = 0.8,
) -> tuple[float, float, float]:
    if len(probabilities) < 20:
        return low_default, review_default, high_default

    review_t = float(probabilities.quantile(0.70))
    high_t = float(probabilities.quantile(0.95))

    review_t = min(max(review_t, 0.25), 0.85)
    high_t = min(max(high_t, review_t + 0.05), 0.95)

    low_t = min(low_default, max(0.15, review_t - 0.15))
    return low_t, review_t, high_t


def risk_category(score: float, review_t: float, high_t: float) -> str:
    if score >= high_t:
        return "High Risk"
    if score >= review_t:
        return "Moderate Risk"
    return "Low Risk"


def compliance_policy(score: float, low_t: float, high_t: float) -> str:
    if score < low_t:
        return "Auto Approve"
    if score < high_t:
        return "Human Review Required"
    return "Escalate to Compliance"


def detect_red_flags(text: str) -> list[str]:
    text = str(text).lower()
    return [word for word in ETHICAL_RED_FLAGS if word in text]


def eu_ai_act_classification(text: str) -> str:
    text = str(text).lower()

    if any(word in text for word in ["biometric", "facial recognition", "emotion detection"]):
        return "High-Risk AI System"
    if any(word in text for word in ["chatbot", "assistant", "automation"]):
        return "Limited Risk AI System"
    return "Minimal Risk AI System"


def _resolve_text_column(df: pd.DataFrame) -> str:
    df.columns = (
        df.columns.str.strip().str.lower().str.replace(r"[^0-9a-zA-Z]+", "_", regex=True).str.strip("_")
    )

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

    for key in preferred_text_keys:
        if key in df.columns:
            return key

    object_cols = [col for col in df.columns if df[col].dtype == "object"]
    if object_cols:
        avg_text_lengths = {col: df[col].fillna("").astype(str).str.len().mean() for col in object_cols}
        return max(avg_text_lengths, key=avg_text_lengths.get)

    raise ValueError(
        "No usable text column found. Expected one of clean_text/proposal/proposals/text/response/instruction."
    )


def monitor_new_records(
    input_csv: Path = DEFAULT_DATA_PATH,
    output_csv: Path = DEFAULT_ALERTS_LOG_PATH,
    min_alert_level: str = "High Risk",
) -> pd.DataFrame:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    df = pd.read_csv(input_csv)
    text_column = _resolve_text_column(df)

    X = vectorizer.transform(df[text_column].fillna(""))
    probs = pd.Series(model.predict_proba(X)[:, 1])

    low_t, review_t, high_t = calibrate_thresholds(probs)

    df["risk_score"] = probs
    df["risk_level"] = df["risk_score"].apply(lambda x: risk_category(float(x), review_t, high_t))
    df["recommended_action"] = df["risk_score"].apply(lambda x: compliance_policy(float(x), low_t, high_t))

    severity_order = {"Low Risk": 0, "Moderate Risk": 1, "High Risk": 2}
    min_order = severity_order.get(min_alert_level, 2)

    alerts = []
    scan_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for idx, row in df.iterrows():
        risk_level = row.get("risk_level", "Low Risk")
        if severity_order.get(risk_level, 0) < min_order:
            continue

        text_value = str(row.get(text_column, ""))
        flags = detect_red_flags(text_value)
        alerts.append(
            {
                "record_id": int(idx),
                "source_file": Path(input_csv).name,
                "scan_timestamp": scan_timestamp,
                "risk_score": float(row.get("risk_score", 0.0)),
                "risk_level": risk_level,
                "recommended_action": row.get("recommended_action", ""),
                "eu_ai_act_category": eu_ai_act_classification(text_value),
                "red_flags": ", ".join(flags) if flags else "",
                "text_excerpt": text_value[:200],
            }
        )

    alerts_df = pd.DataFrame(alerts)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if alerts_df.empty:
        return alerts_df

    if output_csv.exists():
        alerts_df.to_csv(output_csv, mode="a", header=False, index=False)
    else:
        alerts_df.to_csv(output_csv, index=False)

    return alerts_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous batch monitor for compliance risk alerts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA_PATH, help="Path to source CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_ALERTS_LOG_PATH, help="Path to alerts log CSV.")
    parser.add_argument(
        "--min-alert-level",
        type=str,
        default="High Risk",
        choices=["Low Risk", "Moderate Risk", "High Risk"],
        help="Minimum risk level to log as an alert.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    alerts_df = monitor_new_records(
        input_csv=args.input,
        output_csv=args.output,
        min_alert_level=args.min_alert_level,
    )

    if alerts_df.empty:
        print("No alerts generated for the selected threshold.")
    else:
        print(f"Alerts generated: {len(alerts_df)}")
        print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
