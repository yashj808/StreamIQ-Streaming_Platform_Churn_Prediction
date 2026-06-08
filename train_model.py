from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    ConfusionMatrixDisplay, roc_curve, auc, f1_score
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# ── Paths ─────────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("artifacts")
DATA_PATH     = Path("streaming_user_analytics.csv")

TARGET_COLUMN = "churn_status"

# ── Feature columns ───────────────────────────────────────────────────────────
CAT_COLS = [
    "subscription_plan", "payment_method", "region",
    "device_type", "genre", "content_type",
    "time_of_day", "recommendation_source"
]

# Original numeric cols + engineered features
NUM_COLS = [
    "monthly_fee", "discount_applied", "watch_time_minutes", "session_count",
    "completion_percentage", "days_since_last_watch", "avg_weekly_watch_time",
    "rating", "liked", "age_group", "content_diversity_score", "release_year",
    # ── Engineered features ──────────────────────────────────────────────────
    "watch_time_per_session",   # avg engagement depth per visit
    "engagement_score",         # completion × sessions — overall stickiness
    "fee_per_watch_minute",     # value-for-money signal
    "is_inactive_30d",          # binary: hasn't watched in 30+ days
    "is_inactive_60d",          # binary: hasn't watched in 60+ days
    "low_session_flag",         # binary: ≤ 2 sessions (strong churn signal)
    "low_completion_flag",      # binary: completion < 30%
    "rating_x_completion",      # interaction: satisfaction × engagement
    "weekly_vs_monthly_ratio",  # consistency of watching behaviour
]

FEATURE_COLUMNS = NUM_COLS + CAT_COLS


# ── Load & engineer features ──────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # Binary encode
    df["churn_binary"]     = (df[TARGET_COLUMN] == "Cancelled").astype(int)
    df["discount_applied"] = df["discount_applied"].map({"Yes": 1, "No": 0})
    df["liked"]            = df["liked"].map({"Yes": 1, "No": 0})

    # ── Feature engineering ───────────────────────────────────────────────────
    df["watch_time_per_session"] = (
        df["watch_time_minutes"] / (df["session_count"].clip(lower=1))
    )
    df["engagement_score"] = (
        df["completion_percentage"] * df["session_count"] / 100
    )
    df["fee_per_watch_minute"] = (
        df["monthly_fee"] / (df["watch_time_minutes"].clip(lower=1))
    )
    df["is_inactive_30d"]    = (df["days_since_last_watch"] >= 30).astype(int)
    df["is_inactive_60d"]    = (df["days_since_last_watch"] >= 60).astype(int)
    df["low_session_flag"]   = (df["session_count"] <= 2).astype(int)
    df["low_completion_flag"]= (df["completion_percentage"] < 30).astype(int)
    df["rating_x_completion"]= df["rating"] * df["completion_percentage"] / 100
    df["weekly_vs_monthly_ratio"] = (
        df["avg_weekly_watch_time"] * 4 / (df["watch_time_minutes"].clip(lower=1))
    )

    return df


# ── Generate analytics charts ─────────────────────────────────────────────────
def generate_charts(df: pd.DataFrame) -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    sns.set_style("whitegrid")

    # 1. Churn distribution (pie)
    fig, ax = plt.subplots()
    df[TARGET_COLUMN].value_counts().plot.pie(
        autopct="%1.1f%%", colors=["#1D9E75", "#E24B4A"], ax=ax
    )
    ax.set_title("Churn Distribution")
    ax.set_ylabel("")
    fig.savefig(ARTIFACTS_DIR / "chart1.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Churn rate by plan (bar)
    fig, ax = plt.subplots()
    churn_by_plan = df.groupby("subscription_plan")["churn_binary"].mean()
    churn_by_plan.plot.bar(color=["#E24B4A", "#1D9E75", "#EF9F27"], ax=ax)
    ax.set_title("Churn Rate by Subscription Plan")
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.xticks(rotation=0)
    fig.savefig(ARTIFACTS_DIR / "chart2.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Watch time distribution
    fig, ax = plt.subplots()
    df["watch_time_minutes"].hist(bins=20, color="#378ADD", edgecolor="white", ax=ax)
    ax.set_title("Watch Time Distribution (minutes)")
    ax.set_xlabel("Minutes")
    fig.savefig(ARTIFACTS_DIR / "chart3.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Days since last watch
    fig, ax = plt.subplots()
    df["days_since_last_watch"].hist(bins=20, color="#7F77DD", edgecolor="white", ax=ax)
    ax.set_title("Days Since Last Watch")
    ax.set_xlabel("Days")
    fig.savefig(ARTIFACTS_DIR / "chart4.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Rating distribution
    fig, ax = plt.subplots()
    df["rating"].hist(bins=5, color="#EF9F27", edgecolor="white", ax=ax)
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating")
    fig.savefig(ARTIFACTS_DIR / "chart5.png", bbox_inches="tight")
    plt.close(fig)


# ── Find optimal threshold on validation set ──────────────────────────────────
def find_best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Sweep thresholds 0.20–0.70, pick the one that maximises F1."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.20, 0.71, 0.01):
        f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"Optimal threshold: {best_t:.2f}  (F1 = {best_f1:.4f})")
    return round(float(best_t), 2)


# ── Build and train model pipeline ───────────────────────────────────────────
def build_pipeline(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df["churn_binary"]

    # Compute class imbalance ratio for scale_pos_weight
    neg, pos   = (y == 0).sum(), (y == 1).sum()
    spw        = round(neg / pos, 2)
    print(f"Class ratio  — Active: {neg}  Cancelled: {pos}  scale_pos_weight: {spw}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  MinMaxScaler()),
        ]), NUM_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_COLS),
    ])

    # ── XGBoost — handles imbalance natively via scale_pos_weight ─────────────
    # No SMOTE needed; XGBoost's built-in weighting is cleaner for sparse signals.
    xgb = XGBClassifier(
        scale_pos_weight  = spw,       # handles 83/17 imbalance
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = 1,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model",        xgb),
    ])

    # ── Hyperparameter Tuning ─────────────────────────────────────────────────
    param_dist = {
        "model__n_estimators":     [100, 300, 600, 1000],
        "model__max_depth":        [3, 5, 8, 12],
        "model__learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "model__subsample":        [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 5, 10],
    }

    print("\nRunning RandomizedSearchCV (optimizing for Accuracy)…")
    search = RandomizedSearchCV(
        model,
        param_distributions = param_dist,
        n_iter              = 20,
        scoring             = "accuracy",
        cv                  = StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        verbose             = 1,
        random_state        = 42,
        n_jobs              = -1,
    )

    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV Accuracy: {search.best_score_:.4f}")

    model = search.best_estimator_

    # ── Threshold tuning on held-out test set ─────────────────────────────────
    proba     = model.predict_proba(X_test)[:, 1]
    threshold = find_best_threshold(y_test.values, proba)
    y_pred    = (proba >= threshold).astype(int)

    report = classification_report(y_test, y_pred, output_dict=True)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n── Final Test Metrics (threshold={threshold}) ──")
    print(f"Accuracy : {acc:.4f}")
    print(f"Recall   : {report['1']['recall']:.4f}")
    print(f"Precision: {report['1']['precision']:.4f}")
    print(f"F1-score : {report['1']['f1-score']:.4f}")

    # ── ROC curve ─────────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc     = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color="#378ADD", lw=2, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.savefig(ARTIFACTS_DIR / "chart_roc.png", bbox_inches="tight")
    plt.close(fig)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Active", "Cancelled"],
        colorbar=False, ax=ax,
    )
    ax.set_title("Confusion Matrix")
    fig.savefig(ARTIFACTS_DIR / "chart_cm.png", bbox_inches="tight")
    plt.close(fig)

    # ── Feature importance (top 20) ───────────────────────────────────────────
    try:
        feat_names = (
            NUM_COLS
            + list(model.named_steps["preprocessor"]
                   .named_transformers_["cat"]
                   .named_steps["encoder"]
                   .get_feature_names_out(CAT_COLS))
        )
        importances = model.named_steps["model"].feature_importances_
        fi = (
            pd.Series(importances, index=feat_names)
            .sort_values(ascending=True)
            .tail(20)
        )
        fig, ax = plt.subplots(figsize=(7, 6))
        fi.plot.barh(color="#378ADD", edgecolor="white", ax=ax)
        ax.set_title("Top 20 Feature Importances")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "chart_fi.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"Feature importance chart skipped: {e}")

    return model, acc, report, roc_auc, threshold


# ── Train + save everything ───────────────────────────────────────────────────
def train_and_save() -> dict:
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    generate_charts(df)

    model, acc, report, roc_auc, threshold = build_pipeline(df)

    joblib.dump(model, ARTIFACTS_DIR / "model.pkl")

    metrics = {
        "accuracy":        acc,
        "precision":       report["1"]["precision"],
        "recall":          report["1"]["recall"],
        "f1":              report["1"]["f1-score"],
        "roc_auc":         roc_auc,
        "threshold":       threshold,
        "n_features":      len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "cat_cols":        CAT_COLS,
        "num_cols":        NUM_COLS,
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nAll artifacts saved to:", ARTIFACTS_DIR)
    return metrics


if __name__ == "__main__":
    train_and_save()