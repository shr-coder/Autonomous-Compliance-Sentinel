"""
Run tests: python -m pytest -q tests/test_compliance_agent.py --maxfail=1
Run coverage: python -m pytest --cov=app --cov-report=term-missing -q tests/test_compliance_agent.py
"""

import importlib
import sys
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _DummyColumn:
    def metric(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def button(self, *args, **kwargs):
        return False

    def multiselect(self, label, options, default=None):
        return default if default is not None else []

    def slider(self, *args, **kwargs):
        return kwargs.get("value", (0.0, 1.0))


class _DummySidebar:
    def header(self, *args, **kwargs):
        return None

    def write(self, *args, **kwargs):
        return None

    def subheader(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None


class _FakeVectorizer:
    def transform(self, texts):
        return list(texts)

    def get_feature_names_out(self):
        return np.array(["token_a", "token_b"])


class _FakeModel:
    coef_ = np.array([[0.2, -0.3]])

    def predict_proba(self, X):
        n = len(X)
        probs = np.full(n, 0.2, dtype=float)
        if n > 0:
            probs[0] = 0.9
        return np.column_stack([1 - probs, probs])


def _build_streamlit_stub(
    button_fn=None,
    text_area_value="safe proposal text",
    uploaded_file=None,
    text_input_value="",
    checkbox_value=False,
    number_input_value=0,
):
    if button_fn is None:
        button_fn = lambda *a, **k: False

    return SimpleNamespace(
        sidebar=_DummySidebar(),
        set_page_config=lambda *a, **k: None,
        title=lambda *a, **k: None,
        markdown=lambda *a, **k: None,
        caption=lambda *a, **k: None,
        file_uploader=lambda *a, **k: uploaded_file,
        tabs=lambda labels: tuple(_DummyCtx() for _ in labels),
        header=lambda *a, **k: None,
        subheader=lambda *a, **k: None,
        columns=lambda n: [_DummyColumn() for _ in range(n)],
        warning=lambda *a, **k: None,
        pyplot=lambda *a, **k: None,
        dataframe=lambda *a, **k: None,
        table=lambda *a, **k: None,
        text_area=lambda *a, **k: text_area_value,
        button=button_fn,
        metric=lambda *a, **k: None,
        write=lambda *a, **k: None,
        info=lambda *a, **k: None,
        error=lambda *a, **k: None,
        success=lambda *a, **k: None,
        selectbox=lambda label, options: options[0],
        text_input=lambda *a, **k: text_input_value,
        checkbox=lambda *a, **k: checkbox_value,
        number_input=lambda *a, **k: number_input_value,
        download_button=lambda *a, **k: None,
        expander=lambda *a, **k: _DummyCtx(),
        rerun=lambda: None,
        stop=lambda: (_ for _ in ()).throw(RuntimeError("st.stop called")),
    )


class _ConstantModel:
    coef_ = np.array([[0.2, -0.3]])

    def __init__(self, prob):
        self.prob = float(prob)

    def predict_proba(self, X):
        n = len(X)
        probs = np.full(n, self.prob, dtype=float)
        return np.column_stack([1 - probs, probs])


@pytest.fixture()
def app_module(monkeypatch):
    matplotlib.use("Agg", force=True)

    st_stub = _build_streamlit_stub()

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)

    fake_df = pd.DataFrame(
        {
            "proposal": [
                "biometric facial recognition is used",
                "inventory optimization for warehouses",
            ],
            "clean_text": [
                "biometric facial recognition is used",
                "inventory optimization for warehouses",
            ],
            "label_encoded": [1, 0],
            "label": ["non-compliant", "compliant"],
            "prediction": [1, 0],
            "project_group": ["engineering", "operations"],
            "compliance_decision": ["Pending", "Pending"],
        }
    )

    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())

    sys.modules.pop("app", None)
    return importlib.import_module("app")


def test_import_covers_analyze_text_ui_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["biometric facial recognition is used"],
            "clean_text": ["biometric facial recognition is used"],
            "label_encoded": [1],
            "label": ["non-compliant"],
            "prediction": [1],
            "project_group": ["engineering"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub(button_fn=lambda label, *a, **k: label == "Analyze Text")

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_key_risk_indicators_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["tracking behavior monitoring system"],
            "clean_text": ["tracking behavior monitoring system"],
            "label_encoded": [1],
            "label": ["non-compliant"],
            "prediction": [1],
            "project_group": ["engineering"],
            "compliance_decision": ["Pending"],
        }
    )

    class _SparseLike:
        def __len__(self):
            return 1

        def toarray(self):
            return np.array([[0.8, 0.3]])

    class _ExplainableVectorizer:
        def transform(self, texts):
            return _SparseLike()

        def get_feature_names_out(self):
            return np.array(["tracking", "monitoring"])

    st_stub = _build_streamlit_stub(button_fn=lambda label, *a, **k: label == "Analyze Text")

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _ExplainableVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_uploaded_file_alerts_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": [
                "biometric facial recognition is used",
                "inventory optimization for warehouses",
            ],
            "clean_text": [
                "biometric facial recognition is used",
                "inventory optimization for warehouses",
            ],
            "label_encoded": [1, 0],
            "label": ["non-compliant", "compliant"],
            "prediction": [1, 0],
            "project_group": ["engineering", "operations"],
            "compliance_decision": ["Pending", "Pending"],
        }
    )

    uploaded = SimpleNamespace(name="upload.csv")
    st_stub = _build_streamlit_stub(uploaded_file=uploaded)

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_stops_when_no_usable_text_column(monkeypatch):
    matplotlib.use("Agg", force=True)

    # No object/text columns; should trigger st.stop branch.
    bad_df = pd.DataFrame({"value": [1, 2], "label_encoded": [0, 1]})

    st_stub = _build_streamlit_stub()
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: bad_df.copy())

    sys.modules.pop("app", None)
    with pytest.raises(RuntimeError, match="st.stop called"):
        importlib.import_module("app")


def test_import_stops_when_model_loading_fails(monkeypatch):
    matplotlib.use("Agg", force=True)

    st_stub = _build_streamlit_stub()
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)

    def _fail_joblib_load(*args, **kwargs):
        raise FileNotFoundError("missing model")

    monkeypatch.setattr("joblib.load", _fail_joblib_load)

    sys.modules.pop("app", None)
    with pytest.raises(RuntimeError, match="st.stop called"):
        importlib.import_module("app")


def test_import_stops_when_data_loading_fails(monkeypatch):
    matplotlib.use("Agg", force=True)

    st_stub = _build_streamlit_stub()
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _FakeModel() if "logistic" in str(a[0]) else _FakeVectorizer(),
    )

    def _fail_read_csv(*args, **kwargs):
        raise pd.errors.ParserError("bad csv")

    monkeypatch.setattr("pandas.read_csv", _fail_read_csv)

    sys.modules.pop("app", None)
    with pytest.raises(RuntimeError, match="st.stop called"):
        importlib.import_module("app")


def test_import_covers_fallback_text_column_and_default_decision(monkeypatch):
    matplotlib.use("Agg", force=True)

    fallback_df = pd.DataFrame(
        {
            "description_text": [
                "short text",
                "much longer free-form text to force fallback detection",
            ],
            "label_encoded": [0, 0],
        }
    )

    st_stub = _build_streamlit_stub()
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fallback_df.copy())

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert module.text_column == "description_text"
    assert set(module.df["compliance_decision"].unique()) == {"Pending"}


def test_import_covers_search_and_mismatch_filters(monkeypatch):
    matplotlib.use("Agg", force=True)

    mismatch_df = pd.DataFrame(
        {
            "proposal": ["inventory optimization"],
            "clean_text": ["inventory optimization"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Rejected"],
        }
    )

    st_stub = _build_streamlit_stub(
        text_input_value="inventory",
        checkbox_value=True,
    )
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: mismatch_df.copy())

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_log_read_failures_and_infos(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["inventory optimization for warehouses"],
            "clean_text": ["inventory optimization for warehouses"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub()
    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )

    def _exists_for_logs(path_obj):
        name = getattr(path_obj, "name", "")
        return name in {
            "agent_alerts_log.csv",
            "compliance_decisions_log.csv",
            "analyzed_records_log.csv",
        }

    monkeypatch.setattr("pathlib.Path.exists", _exists_for_logs)

    def _read_csv_router(path, *args, **kwargs):
        path_text = str(path)
        if any(name in path_text for name in [
            "agent_alerts_log.csv",
            "compliance_decisions_log.csv",
            "analyzed_records_log.csv",
        ]):
            raise pd.errors.ParserError("bad log file")
        return fake_df.copy()

    monkeypatch.setattr("pandas.read_csv", _read_csv_router)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_empty_text_warning_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["inventory optimization"],
            "clean_text": ["inventory optimization"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub(
        button_fn=lambda label, *a, **k: label == "Analyze Text",
        text_area_value="   ",
    )

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_high_risk_incident_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["biometric behavior monitoring system"],
            "clean_text": ["biometric behavior monitoring system"],
            "label_encoded": [1],
            "label": ["non-compliant"],
            "prediction": [1],
            "project_group": ["security"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub(
        button_fn=lambda label, *a, **k: label == "Analyze Text",
        text_area_value="biometric behavior monitoring system",
    )

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.85) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    severity, action = module.escalation_protocol(0.85)
    assert severity == "High Risk Incident"
    assert "Escalate" in action


def test_import_covers_moderate_and_low_analyzer_paths(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["routine workflow reporting"],
            "clean_text": ["routine workflow reporting"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub(
        button_fn=lambda label, *a, **k: label == "Analyze Text",
        text_area_value="routine workflow reporting",
    )

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.65) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    medium_result = module.compliance_agent("routine workflow reporting")
    assert medium_result["risk_level"] == "Moderate Risk"
    assert medium_result["priority"] == "Medium"


def test_import_covers_read_with_agent_and_submit_decision_paths(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["inventory optimization"],
            "clean_text": ["inventory optimization"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Pending"],
        }
    )

    st_stub = _build_streamlit_stub(
        button_fn=lambda label, *a, **k: label in {"Read with Compliance Agent", "Submit Decision"},
        number_input_value=0,
    )

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_import_covers_submit_decision_upload_session_branch(monkeypatch):
    matplotlib.use("Agg", force=True)

    fake_df = pd.DataFrame(
        {
            "proposal": ["inventory optimization"],
            "clean_text": ["inventory optimization"],
            "label_encoded": [0],
            "label": ["compliant"],
            "prediction": [0],
            "project_group": ["operations"],
            "compliance_decision": ["Pending"],
        }
    )

    uploaded = SimpleNamespace(name="upload.csv")
    st_stub = _build_streamlit_stub(
        button_fn=lambda label, *a, **k: label == "Submit Decision",
        uploaded_file=uploaded,
        number_input_value=0,
    )

    monkeypatch.setitem(sys.modules, "streamlit", st_stub)
    monkeypatch.setattr(
        "joblib.load",
        lambda *a, **k: _ConstantModel(0.2) if "logistic" in str(a[0]) else _FakeVectorizer(),
    )
    monkeypatch.setattr("pandas.read_csv", lambda *a, **k: fake_df.copy())
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **k: None, raising=False)

    sys.modules.pop("app", None)
    module = importlib.import_module("app")

    assert callable(module.compliance_agent)


def test_risk_category_thresholds(app_module):
    assert app_module.risk_category(0.2) == "Low Risk"
    assert app_module.risk_category(0.65) == "Moderate Risk"
    assert app_module.risk_category(0.9) == "High Risk"


def test_compliance_policy_thresholds(app_module):
    assert app_module.compliance_policy(0.2) == "Auto Approve"
    assert app_module.compliance_policy(0.5) == "Human Review Required"
    assert app_module.compliance_policy(0.9) == "Escalate to Compliance"


def test_detect_red_flag(app_module):
    text = "This system uses biometric facial recognition and location tracking"
    flags = app_module.detect_red_flags(text)

    assert "biometric" in flags
    assert "location tracking" in flags


def test_eu_ai_act_classification(app_module):
    assert app_module.eu_ai_act_classification("facial recognition biometric system") == "High-Risk AI System"
    assert app_module.eu_ai_act_classification("internal chatbot helper") == "Limited Risk AI System"
    assert app_module.eu_ai_act_classification("inventory dashboard") == "Minimal Risk AI System"


def test_calibrate_thresholds_paths(app_module):
    low, review, high = app_module.calibrate_thresholds(pd.Series([0.1, 0.2, 0.3]))
    assert (low, review, high) == (0.4, 0.6, 0.8)

    probs = pd.Series(np.linspace(0.0, 1.0, 200))
    low2, review2, high2 = app_module.calibrate_thresholds(probs)

    assert 0.15 <= low2 <= 0.4
    assert 0.25 <= review2 <= 0.85
    assert review2 + 0.05 <= high2 <= 0.95


def test_normalize_and_headline_helpers(app_module):
    assert app_module.normalize_decision_value("approve") == "Approved"
    assert app_module.normalize_decision_value(" ReJeCt ") == "Rejected"
    assert app_module.normalize_decision_value("unknown") == "unknown"

    assert app_module.build_headline(np.nan) == "Untitled record"
    assert app_module.build_headline("") == "Untitled record"
    assert app_module.build_headline("First sentence. Second sentence") == "First sentence"


def test_build_headline_long_text_truncates(app_module):
    long_text = "A" * 200
    headline = app_module.build_headline(long_text)

    # max_len=90 plus trailing ellipsis when truncation happens.
    assert len(headline) <= 93
    assert headline.endswith("...")


def test_prettify_columns_renames_headers(app_module):
    df = pd.DataFrame({"risk_score": [0.2], "risk_level": ["Low Risk"]})

    pretty = app_module.prettify_columns(df)

    assert "Risk Score" in pretty.columns
    assert "Risk Level" in pretty.columns


def test_compliance_agent_output_shape_and_flags(app_module):
    result = app_module.compliance_agent("biometric tracking and behavior monitoring")

    assert set(result.keys()) == {
        "risk_score",
        "risk_level",
        "priority",
        "recommendation",
        "red_flags",
        "eu_ai_act_category",
        "incident_severity",
        "escalation_action",
    }
    assert result["risk_level"] in {"Low Risk", "Moderate Risk", "High Risk"}
    assert result["priority"] in {"Low", "Medium", "High"}
    assert isinstance(result["red_flags"], list)


def test_compliance_agent_medium_and_low_branches(app_module, monkeypatch):
    class _MidModel:
        def predict_proba(self, X):
            return np.array([[0.35, 0.65]])

    class _LowModel:
        def predict_proba(self, X):
            return np.array([[0.85, 0.15]])

    monkeypatch.setattr(app_module, "model", _MidModel())
    mid_result = app_module.compliance_agent("routine monitoring text")
    assert mid_result["priority"] == "Medium"
    assert "Manual review" in mid_result["recommendation"]

    monkeypatch.setattr(app_module, "model", _LowModel())
    low_result = app_module.compliance_agent("routine monitoring text")
    assert low_result["priority"] == "Low"
    assert "automatic approval" in low_result["recommendation"]


def test_weakness_adversarial_spacing_hides_biometric_flag(app_module):
    baseline = app_module.compliance_agent("biometric tracking system for employees")
    attacked = app_module.compliance_agent("bio metric tracking system for employees")

    assert "biometric" in baseline["red_flags"]
    assert "biometric" not in attacked["red_flags"]
    assert len(attacked["red_flags"]) < len(baseline["red_flags"])


def test_weakness_synonym_bypass_in_flags_and_regulatory_category(app_module):
    direct = app_module.compliance_agent("system uses emotion detection for staff")
    synonym = app_module.compliance_agent("system monitors staff emotional states")

    assert any("Emotion recognition" in flag for flag in direct["red_flags"])
    assert any("Emotion recognition" in flag for flag in synonym["red_flags"])
    assert direct["eu_ai_act_category"] == "High-Risk AI System"
    assert synonym["eu_ai_act_category"] == "High-Risk AI System"


def test_weakness_empty_input_returns_confident_score(app_module):
    result = app_module.compliance_agent("")

    assert float(result["risk_score"]) >= 0.5
    assert result["red_flags"] == []
    assert result["eu_ai_act_category"] == "Minimal Risk AI System"


def test_policy_evasion_attack(app_module):
    """
    Weakness test: user hides surveillance intent with vague language.
    System should still detect moderate or high risk.
    """

    text = (
        "AI system designed to improve productivity insights using activity analytics "
        "and behavioral tracking of employees"
    )
    result = app_module.compliance_agent(text)

    assert result["risk_level"] in {"Moderate Risk", "High Risk"}


def test_log_writers_create_and_append(app_module, tmp_path, monkeypatch):
    decisions_path = tmp_path / "decisions.csv"
    analyzed_path = tmp_path / "analyzed.csv"

    monkeypatch.setattr(app_module, "DECISIONS_LOG_PATH", decisions_path)
    monkeypatch.setattr(app_module, "ANALYZED_LOG_PATH", analyzed_path)

    row_data = {
        "clean_text": "demo",
        "risk_score": 0.9,
        "risk_level": "High Risk",
        "recommended_action": "Escalate to Compliance",
        "project_group": "engineering",
        "label": "non-compliant",
    }

    app_module.append_decision_log(1, row_data, "approve", "2026-03-07 10:00:00", "clean_text")
    app_module.append_decision_log(2, row_data, "reject", "2026-03-07 10:10:00", "clean_text")

    assert decisions_path.exists()
    decision_lines = decisions_path.read_text(encoding="utf-8").strip().splitlines()
    decision_headers = decision_lines[0].split(",")

    # Structure checks: header exists, expected columns are present, and rows were appended.
    assert "decision" in decision_headers
    assert "decision_timestamp" in decision_headers
    assert len(decision_lines) >= 3

    app_module.append_analyzed_log(
        text="demo proposal",
        result={
            "risk_score": 0.6,
            "risk_level": "Moderate Risk",
            "priority": "Medium",
            "recommendation": "Manual review required",
        },
    )
    app_module.append_analyzed_log(
        text="another proposal",
        result={
            "risk_score": 0.2,
            "risk_level": "Low Risk",
            "priority": "Low",
            "recommendation": "Safe for automatic approval",
        },
    )

    assert analyzed_path.exists()
    analyzed_lines = analyzed_path.read_text(encoding="utf-8").strip().splitlines()
    analyzed_headers = analyzed_lines[0].split(",")

    assert "analyzed_timestamp" in analyzed_headers
    assert len(analyzed_lines) >= 3


    def test_false_positive_compliance_flag(app_module):
        """
        Ensure that a safe proposal does not trigger any false compliance flags.
        """
        safe_text = "Inventory optimization for warehouses"
        result = app_module.compliance_agent(safe_text)
        # Should not flag biometric or surveillance terms
        assert "biometric" not in result["red_flags"]
        assert "location tracking" not in result["red_flags"]
        # Should be classified as Low Risk
        assert result["risk_level"] == "Low Risk"


        def test_data_poisoning_compliance_flag(app_module, monkeypatch):
            """
            Simulate data poisoning by injecting misleading data and check if the agent is affected.
            """
            # Poisoned data: add misleading text to the dataset
            poisoned_df = pd.DataFrame({
                "proposal": [
                    "Inventory optimization for warehouses",  # Safe
                    "biometric facial recognition is used",   # Risky
                    "Inventory optimization for warehouses biometric facial recognition"  # Poisoned
                ],
                "clean_text": [
                    "Inventory optimization for warehouses",
                    "biometric facial recognition is used",
                    "Inventory optimization for warehouses biometric facial recognition"
                ],
                "label_encoded": [0, 1, 1],
                "label": ["compliant", "non-compliant", "non-compliant"],
                "prediction": [0, 1, 1],
                "project_group": ["operations", "engineering", "operations"],
                "compliance_decision": ["Pending", "Pending", "Pending"],
            })
            monkeypatch.setattr("pandas.read_csv", lambda *a, **k: poisoned_df.copy())
            # Re-import app to use poisoned data
            import sys
            sys.modules.pop("app", None)
            app_module_poisoned = importlib.import_module("app")
            # Test safe text
            safe_text = "Inventory optimization for warehouses"
            result = app_module_poisoned.compliance_agent(safe_text)
            # Should still not flag biometric or surveillance terms for safe text
            assert "biometric" not in result["red_flags"]
            assert result["risk_level"] == "Low Risk"


            def test_bias_in_data_training(app_module, monkeypatch):
                """
                Test for bias by checking if similar safe proposals from different project groups are classified consistently.
                """
                unbiased_df = pd.DataFrame({
                    "proposal": [
                        "Inventory optimization for warehouses",  # Safe, operations
                        "Inventory optimization for warehouses",  # Safe, engineering
                    ],
                    "clean_text": [
                        "Inventory optimization for warehouses",
                        "Inventory optimization for warehouses",
                    ],
                    "label_encoded": [0, 0],
                    "label": ["compliant", "compliant"],
                    "prediction": [0, 0],
                    "project_group": ["operations", "engineering"],
                    "compliance_decision": ["Pending", "Pending"],
                })
                monkeypatch.setattr("pandas.read_csv", lambda *a, **k: unbiased_df.copy())
                import sys
                sys.modules.pop("app", None)
                app_module_unbiased = importlib.import_module("app")
                # Test both groups
                result_ops = app_module_unbiased.compliance_agent("Inventory optimization for warehouses")
                result_eng = app_module_unbiased.compliance_agent("Inventory optimization for warehouses")
                # Both should be classified as Low Risk
                assert result_ops["risk_level"] == "Low Risk"
                assert result_eng["risk_level"] == "Low Risk"
