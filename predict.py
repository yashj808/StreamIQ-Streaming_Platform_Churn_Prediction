from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd

_MODEL      = None
_THRESHOLD  = 0.50          # overridden at runtime from metrics.json if available
_MODEL_PATH = Path("artifacts/model.pkl")
_METRICS_PATH = Path("artifacts/metrics.json")


def _get_model():
    """Lazy-load model so import never crashes if pkl doesn't exist yet."""
    global _MODEL, _THRESHOLD
    if _MODEL is None:
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model not found. Run `python train_model.py` first."
            )
        _MODEL = joblib.load(_MODEL_PATH)
        # Load the auto-tuned threshold saved during training
        if _METRICS_PATH.exists():
            import json
            _THRESHOLD = json.loads(_METRICS_PATH.read_text()).get("threshold", 0.50)
    return _MODEL


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the same engineered columns that train_model.py creates,
    so the pipeline always receives the full feature set.
    """
    df = df.copy()

    # Binary encode (consistent with train_model.py)
    if "discount_applied" in df.columns:
        df["discount_applied"] = df["discount_applied"].map({"Yes": 1, "No": 0})
    if "liked" in df.columns:
        df["liked"] = df["liked"].map({"Yes": 1, "No": 0})

    df["watch_time_per_session"] = (
        df["watch_time_minutes"] / df["session_count"].clip(lower=1)
    )
    df["engagement_score"] = (
        df["completion_percentage"] * df["session_count"] / 100
    )
    df["fee_per_watch_minute"] = (
        df["monthly_fee"] / df["watch_time_minutes"].clip(lower=1)
    )
    df["is_inactive_30d"]     = (df["days_since_last_watch"] >= 30).astype(int)
    df["is_inactive_60d"]     = (df["days_since_last_watch"] >= 60).astype(int)
    df["low_session_flag"]    = (df["session_count"] <= 2).astype(int)
    df["low_completion_flag"] = (df["completion_percentage"] < 30).astype(int)
    df["rating_x_completion"] = df["rating"] * df["completion_percentage"] / 100
    df["weekly_vs_monthly_ratio"] = (
        df["avg_weekly_watch_time"] * 4 / df["watch_time_minutes"].clip(lower=1)
    )
    return df


def predict_churn_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a DataFrame with the original 20 feature columns (no engineered
    features needed — this function adds them automatically).

    Returns a copy with four new columns:
        churn_probability  – float in [0, 1]
        risk_level         – 'High Risk' | 'Medium Risk' | 'Low Risk'
        predicted_label    – 'Cancelled' | 'Active'
        recommendation     – action string
    """
    model = _get_model()

    # Add engineered features before passing to pipeline
    df_feat = _engineer_features(df)

    proba = model.predict_proba(df_feat)[:, 1]

    result = df.copy()
    result["churn_probability"] = proba

    # ── Risk bucketing (probability-driven) ───────────────────────────────────
    def get_risk(p: float) -> str:
        if p >= _THRESHOLD:
            return "High Risk"
        if p >= _THRESHOLD * 0.65:
            return "Medium Risk"
        return "Low Risk"

    result["risk_level"] = result["churn_probability"].apply(get_risk)

    # ── Predicted label ───────────────────────────────────────────────────────
    result["predicted_label"] = result["risk_level"].map(
        {"High Risk": "Cancelled", "Medium Risk": "Active", "Low Risk": "Active"}
    )

    # ── Recommendations ───────────────────────────────────────────────────────
    _REC = {
        "High Risk":   "Immediate retention offer — discount or plan upgrade",
        "Medium Risk": "Send re-engagement email with personalised content",
        "Low Risk":    "No action needed — monitor monthly",
    }
    result["recommendation"] = result["risk_level"].map(_REC)

    return result[[
        "churn_probability",
        "predicted_label",
        "risk_level",
        "recommendation",
    ]]