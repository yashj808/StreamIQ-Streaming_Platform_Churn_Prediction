"""
StreamIQ — Churn Intelligence Dashboard
Professional dark-theme BI application.
"""
import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st

from train_model import train_and_save
from predict import predict_churn_risk

# ── Constants ─────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("artifacts")
DATA_PATH     = Path("streaming_user_analytics.csv")

PLAN_FEE = {"Basic": 8.99, "Standard": 13.99, "Premium": 17.99}

RISK_COLOR = {
    "High Risk":   "#FF5C5C",
    "Medium Risk": "#FFAA33",
    "Low Risk":    "#2ECC71",
}

# ── Chart Theme ───────────────────────────────────────────────────────────────
BG       = "#0F1117"
CARD_BG  = "#1A1D27"
BORDER   = "#2A2D3A"
TEXT     = "#E8EAF0"
MUTED    = "#7C7F93"
ACCENT   = "#4F8EF7"
GREEN    = "#2ECC71"
RED      = "#FF5C5C"
AMBER    = "#FFAA33"
PURPLE   = "#9B7FE8"

def set_chart_style():
    plt.rcParams.update({
        "figure.facecolor":  CARD_BG,
        "axes.facecolor":    CARD_BG,
        "axes.edgecolor":    BORDER,
        "axes.labelcolor":   MUTED,
        "axes.titlecolor":   TEXT,
        "axes.titlesize":    11,
        "axes.labelsize":    9,
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "text.color":        TEXT,
        "grid.color":        BORDER,
        "grid.linewidth":    0.5,
        "legend.facecolor":  CARD_BG,
        "legend.edgecolor":  BORDER,
        "legend.labelcolor": TEXT,
        "legend.fontsize":   8,
    })

set_chart_style()


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading model metrics…")
def load_metrics() -> dict:
    if not (ARTIFACTS_DIR / "metrics.json").exists():
        return train_and_save()
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text())


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["churn_binary"]     = (df["churn_status"] == "Cancelled").astype(int)
    df["discount_applied"] = df["discount_applied"].map({"Yes": 1, "No": 0})
    df["liked"]            = df["liked"].map({"Yes": 1, "No": 0})
    return df


def metric_card(label: str, value: str, delta: str = "", color: str = "#E8EAF0") -> None:
    st.markdown(
        f"""
        <div style="
            background:{CARD_BG};
            border:1px solid {BORDER};
            border-radius:10px;
            padding:18px 16px 14px;
            text-align:center;
            height:100px;
            display:flex;
            flex-direction:column;
            justify-content:center;
        ">
          <p style="font-size:10px;color:{MUTED};margin:0 0 6px;
                    text-transform:uppercase;letter-spacing:.12em;font-weight:600">
            {label}
          </p>
          <p style="font-size:28px;font-weight:700;margin:0;
                    color:{color};line-height:1.1;letter-spacing:-.02em">
            {value}
          </p>
          {"<p style='font-size:11px;color:"+MUTED+";margin:5px 0 0'>"+delta+"</p>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge(risk: str) -> str:
    color = RISK_COLOR.get(risk, TEXT)
    bg    = color + "22"
    return (
        f"<span style='background:{bg};color:{color};border:1px solid {color}44;"
        f"border-radius:20px;padding:3px 12px;font-size:12px;font-weight:600;"
        f"letter-spacing:.04em'>{risk}</span>"
    )


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StreamIQ — Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
  }}
  .stApp {{
    background-color: {BG};
    color: {TEXT};
  }}
  section[data-testid="stSidebar"] {{
    background-color: {CARD_BG} !important;
    border-right: 1px solid {BORDER};
  }}
  .stTabs [data-baseweb="tab-list"] {{
    background: {CARD_BG};
    border-radius: 10px;
    padding: 4px;
    border: 1px solid {BORDER};
    gap: 2px;
  }}
  .stTabs [data-baseweb="tab"] {{
    background: transparent;
    color: {MUTED};
    border-radius: 7px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: 500;
    border: none;
  }}
  .stTabs [aria-selected="true"] {{
    background: {ACCENT}22 !important;
    color: {ACCENT} !important;
    font-weight: 600;
  }}
  .stTabs [data-baseweb="tab-highlight"] {{
    display: none;
  }}
  .stButton > button {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 13px;
    padding: 8px 20px;
    letter-spacing: .02em;
    transition: opacity .2s;
  }}
  .stButton > button:hover {{
    opacity: .88;
    color: white;
    border: none;
  }}
  .stButton > button[kind="secondary"] {{
    background: {BORDER};
    color: {TEXT};
  }}
  div[data-testid="stSelectbox"] > div,
  div[data-testid="stMultiSelect"] > div {{
    background: {CARD_BG} !important;
    border-color: {BORDER} !important;
    color: {TEXT} !important;
  }}
  .stSlider [data-testid="stThumb"] {{
    background: {ACCENT};
  }}
  div[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    overflow: hidden;
  }}
  .stAlert {{
    border-radius: 10px;
  }}
  hr {{
    border-color: {BORDER} !important;
    margin: 20px 0 !important;
  }}
  h1, h2, h3, h4, h5 {{
    color: {TEXT} !important;
    font-weight: 600;
  }}
  .stCaption {{
    color: {MUTED};
  }}
  code {{
    font-family: 'DM Mono', monospace;
    background: {BORDER} !important;
    color: {ACCENT} !important;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 12px;
  }}
  p, li {{
    color: {TEXT};
  }}
</style>
""", unsafe_allow_html=True)


# ── Load assets ───────────────────────────────────────────────────────────────
metrics = load_metrics()
df_full = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:8px 0 20px">
      <p style="font-size:22px;font-weight:700;color:{TEXT};margin:0;letter-spacing:-.03em">
        📡 StreamIQ
      </p>
      <p style="font-size:12px;color:{MUTED};margin:4px 0 0;letter-spacing:.06em;text-transform:uppercase">
        Churn Intelligence Platform
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600;margin-bottom:10px'>Model Config</p>", unsafe_allow_html=True)
    
    for label, val in [
        ("Algorithm", "Random Forest + SMOTE"),
        ("Features",  str(metrics.get("n_features", 20))),
        ("Threshold", str(metrics.get("threshold", 0.30))),
    ]:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:6px 0;border-bottom:1px solid {BORDER}">
          <span style="font-size:12px;color:{MUTED}">{label}</span>
          <span style="font-size:12px;color:{TEXT};font-weight:500;
                       font-family:'DM Mono',monospace">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600;margin-bottom:10px'>Performance</p>", unsafe_allow_html=True)

    perf_items = [
        ("Accuracy",  f"{metrics['accuracy']:.1%}",           MUTED),
        ("Recall",    f"{metrics['recall']:.1%}",             GREEN),
        ("Precision", f"{metrics['precision']:.1%}",          AMBER),
        ("F1-Score",  f"{metrics.get('f1', 0):.1%}",          ACCENT),
        ("ROC AUC",   f"{metrics.get('roc_auc', 0):.3f}",     PURPLE),
    ]
    for label, val, color in perf_items:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:6px 0;border-bottom:1px solid {BORDER}">
          <span style="font-size:12px;color:{MUTED}">{label}</span>
          <span style="font-size:13px;color:{color};font-weight:700;
                       font-family:'DM Mono',monospace">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:24px'></div>", unsafe_allow_html=True)
    if st.button("🔄  Retrain Model", use_container_width=True):
        st.cache_data.clear()
        train_and_save()
        st.success("Model retrained successfully!")
        st.rerun()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_dash, tab_predict = st.tabs([
    "  📊  Dashboard  ",
    "  🔍  Single Prediction  ",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_dash:
    st.markdown(f"""
    <div style="padding:8px 0 4px">
      <h2 style="margin:0;font-size:24px;font-weight:700;letter-spacing:-.03em">
        Overview
      </h2>
      <p style="color:{MUTED};font-size:13px;margin:4px 0 0">
        Real-time subscriber analytics & churn intelligence
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: metric_card("Total Users",   f"{len(df_full):,}", color=TEXT)
    with c2: metric_card("Churn Rate",    f"{df_full['churn_binary'].mean():.1%}", color=RED)
    with c3: metric_card("Active Users",  f"{(df_full['churn_status']=='Active').sum():,}", color=GREEN)
    with c4: metric_card("Model Recall",  f"{metrics['recall']:.1%}", "catches at-risk users", color=ACCENT)
    with c5: metric_card("F1-Score",      f"{metrics.get('f1', 0):.1%}", color=PURPLE)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # Filters
    st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600'>Filters</p>", unsafe_allow_html=True)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        plan_filter = st.multiselect("Subscription Plan", ["Basic", "Standard", "Premium"],
                                     default=["Basic", "Standard", "Premium"],
                                     label_visibility="collapsed",
                                     placeholder="Select plans…")
    with col_f2:
        region_filter = st.multiselect("Region", df_full["region"].unique().tolist(),
                                        default=df_full["region"].unique().tolist(),
                                        label_visibility="collapsed",
                                        placeholder="Select regions…")
    with col_f3:
        status_filter = st.multiselect("Status", ["Active", "Cancelled"],
                                        default=["Active", "Cancelled"],
                                        label_visibility="collapsed",
                                        placeholder="Select status…")

    df = df_full[
        df_full["subscription_plan"].isin(plan_filter) &
        df_full["region"].isin(region_filter) &
        df_full["churn_status"].isin(status_filter)
    ]

    st.markdown(
        f"<p style='font-size:12px;color:{MUTED};margin:6px 0 0'>"
        f"Showing <b style='color:{TEXT}'>{len(df):,}</b> of {len(df_full):,} users</p>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Empty-state guard ──────────────────────────────────────────────────────
    if df.empty:
        st.markdown(f"""
        <div style="background:{CARD_BG};border:1px solid {BORDER};border-radius:12px;
                    padding:48px 24px;text-align:center;margin-top:8px">
          <p style="font-size:32px;margin:0 0 12px">🔍</p>
          <p style="font-size:16px;font-weight:600;color:{TEXT};margin:0 0 6px">No data matches your filters</p>
          <p style="font-size:13px;color:{MUTED};margin:0">
            Adjust the Plan, Region, or Status filters above to see results.
          </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Charts row 1
        ch1, ch2, ch3 = st.columns(3)

        with ch1:
            st.markdown(f"<p style='font-size:13px;font-weight:600;color:{TEXT};margin-bottom:8px'>Churn by Plan</p>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4, 2.8))
            fig.patch.set_facecolor(CARD_BG)
            data = df.groupby("subscription_plan")["churn_binary"].mean().reindex(["Basic", "Standard", "Premium"])
            data = data.dropna()
            if not data.empty:
                colors = [RED, AMBER, GREEN][:len(data)]
                bars = ax.bar(data.index, data.values, color=colors, width=0.5, edgecolor="none", zorder=3)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
                ax.set_ylim(0, max(data.values) * 1.35)
                ax.grid(axis="y", zorder=0)
                ax.set_axisbelow(True)
                for bar, val in zip(bars, data.values):
                    ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                            f"{val:.1%}", ha="center", va="bottom",
                            fontsize=9, fontweight="600", color=TEXT)
                ax.yaxis.set_visible(False)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED, fontsize=11)
            sns.despine(ax=ax, left=True, bottom=True)
            ax.tick_params(left=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with ch2:
            st.markdown(f"<p style='font-size:13px;font-weight:600;color:{TEXT};margin-bottom:8px'>Churn by Region</p>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4, 2.8))
            fig.patch.set_facecolor(CARD_BG)
            data = df.groupby("region")["churn_binary"].mean().sort_values(ascending=True)
            if not data.empty:
                bars = ax.barh(data.index, data.values, color=ACCENT, edgecolor="none",
                               height=0.55, zorder=3)
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
                ax.grid(axis="x", zorder=0)
                ax.set_axisbelow(True)
                for bar, val in zip(bars, data.values):
                    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                            f"{val:.1%}", va="center", fontsize=8, fontweight="600", color=TEXT)
                ax.xaxis.set_visible(False)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED, fontsize=11)
            sns.despine(ax=ax, left=True, bottom=True)
            ax.tick_params(left=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with ch3:
            st.markdown(f"<p style='font-size:13px;font-weight:600;color:{TEXT};margin-bottom:8px'>Churn by Device</p>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4, 2.8))
            fig.patch.set_facecolor(CARD_BG)
            data = df.groupby("device_type")["churn_binary"].mean().sort_values(ascending=True)
            if not data.empty:
                bars = ax.barh(data.index, data.values, color=PURPLE, edgecolor="none",
                               height=0.55, zorder=3)
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
                ax.grid(axis="x", zorder=0)
                ax.set_axisbelow(True)
                for bar, val in zip(bars, data.values):
                    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                            f"{val:.1%}", va="center", fontsize=8, fontweight="600", color=TEXT)
                ax.xaxis.set_visible(False)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED, fontsize=11)
            sns.despine(ax=ax, left=True, bottom=True)
            ax.tick_params(left=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # Charts row 2
        ch4, ch5 = st.columns(2)

        with ch4:
            st.markdown(f"<p style='font-size:13px;font-weight:600;color:{TEXT};margin-bottom:8px'>Watch Time by Churn Status</p>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 2.8))
            fig.patch.set_facecolor(CARD_BG)
            has_data = False
            for status, color in [("Active", GREEN), ("Cancelled", RED)]:
                sub = df[df["churn_status"] == status]["watch_time_minutes"].dropna()
                if not sub.empty:
                    ax.hist(sub, bins=20, alpha=0.75, label=status, color=color, edgecolor="none")
                    has_data = True
            if has_data:
                ax.set_xlabel("Watch Time (minutes)")
                ax.grid(axis="y", zorder=0)
                ax.set_axisbelow(True)
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED, fontsize=11)
            sns.despine(ax=ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with ch5:
            st.markdown(f"<p style='font-size:13px;font-weight:600;color:{TEXT};margin-bottom:8px'>Days Inactive by Churn Status</p>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 2.8))
            fig.patch.set_facecolor(CARD_BG)
            has_data = False
            for status, color in [("Active", GREEN), ("Cancelled", RED)]:
                sub = df[df["churn_status"] == status]["days_since_last_watch"].dropna()
                if not sub.empty:
                    ax.hist(sub, bins=20, alpha=0.75, label=status, color=color, edgecolor="none")
                    has_data = True
            if has_data:
                ax.set_xlabel("Days Since Last Watch")
                ax.grid(axis="y", zorder=0)
                ax.set_axisbelow(True)
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED, fontsize=11)
            sns.despine(ax=ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # Model evaluation
    roc_path = ARTIFACTS_DIR / "chart_roc.png"
    cm_path  = ARTIFACTS_DIR / "chart_cm.png"
    if roc_path.exists() and cm_path.exists():
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        st.markdown(f"<p style='font-size:15px;font-weight:600;color:{TEXT};margin-bottom:12px'>Model Evaluation</p>", unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        with mc1:
            st.image(str(roc_path), caption="ROC Curve", use_container_width=True)
        with mc2:
            st.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SINGLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown(f"""
    <div style="padding:8px 0 4px">
      <h2 style="margin:0;font-size:24px;font-weight:700;letter-spacing:-.03em">
        Single User Prediction
      </h2>
      <p style="color:{MUTED};font-size:13px;margin:4px 0 0">
        Fill in the user profile below and click <b>Predict Churn Risk</b>
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600;margin-bottom:12px'>Subscription & Demographics</p>", unsafe_allow_html=True)
        plan        = st.selectbox("Subscription Plan", ["Basic", "Standard", "Premium"])
        fee         = PLAN_FEE[plan]
        st.markdown(f"<p style='font-size:12px;color:{MUTED};margin:-8px 0 8px'>Monthly fee: <b style='color:{ACCENT}'>${fee}</b></p>", unsafe_allow_html=True)
        payment     = st.selectbox("Payment Method", ["Card", "Wallet", "Bank Transfer"])
        discount    = st.selectbox("Discount Applied", ["Yes", "No"])
        age_group   = st.selectbox("Age Group", [17, 21, 30, 40, 50, 60])
        gender      = st.selectbox("Gender", ["Female", "Male"])
        region      = st.selectbox("Region", ["Africa", "Asia", "Europe", "North America", "South America"])

    with col_b:
        st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600;margin-bottom:12px'>Viewing Behaviour</p>", unsafe_allow_html=True)
        watch       = st.slider("Watch Time (minutes)", 10, 200, 80)
        sessions    = st.slider("Session Count", 1, 10, 3)
        completion  = st.slider("Completion %", 10, 100, 70)
        days        = st.slider("Days Since Last Watch", 0, 90, 10)
        weekly      = st.slider("Avg Weekly Watch Time (min)", 50, 600, 200)
        rating      = st.slider("Content Rating", 1, 5, 4)
        liked       = st.selectbox("Liked Content", ["Yes", "No"])

    st.markdown(f"<p style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.1em;font-weight:600;margin-bottom:12px;margin-top:8px'>Content Profile</p>", unsafe_allow_html=True)
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        device    = st.selectbox("Device Type", ["Mobile", "TV", "Tablet", "Laptop"])
        genre     = st.selectbox("Genre", ["Action","Animation","Comedy","Documentary","Drama","Romance","Sci-Fi","Thriller"])
    with cc2:
        content_t = st.selectbox("Content Type", ["Movie", "Series"])
        time_day  = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
    with cc3:
        rec_source = st.selectbox("Recommendation Source", ["Algorithm", "Ads", "Friend", "Search", "Trending"])
        diversity  = st.slider("Content Diversity Score", 0.0, 1.0, 0.5, 0.01)
        rel_year   = st.slider("Release Year", 2000, 2024, 2015)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    if st.button("🔍  Predict Churn Risk", type="primary", use_container_width=False):
        input_df = pd.DataFrame([{
            "monthly_fee":            fee,
            "discount_applied":       1 if discount == "Yes" else 0,
            "watch_time_minutes":     watch,
            "session_count":          sessions,
            "completion_percentage":  completion,
            "days_since_last_watch":  days,
            "avg_weekly_watch_time":  weekly,
            "rating":                 rating,
            "liked":                  1 if liked == "Yes" else 0,
            "age_group":              age_group,
            "content_diversity_score": diversity,
            "release_year":           rel_year,
            "subscription_plan":      plan,
            "payment_method":         payment,
            "region":                 region,
            "device_type":            device,
            "genre":                  genre,
            "content_type":           content_t,
            "time_of_day":            time_day,
            "recommendation_source":  rec_source,
        }])

        res  = predict_churn_risk(input_df).iloc[0]
        risk = res["risk_level"]
        color = RISK_COLOR[risk]

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.divider()

        r1, r2, r3 = st.columns(3)
        with r1: metric_card("Churn Probability", f"{res['churn_probability']:.1%}", color=color)
        with r2: metric_card("Risk Level",        risk, color=color)
        with r3: metric_card("Prediction",        res["predicted_label"], color=ACCENT)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        # Alert banner
        if risk == "High Risk":
            st.markdown(f"""
            <div style="background:{RED}18;border:1px solid {RED}55;border-left:4px solid {RED};
                        border-radius:8px;padding:14px 18px;margin-top:8px">
              <p style="margin:0;color:{RED};font-weight:700;font-size:14px">
                🔴  High Risk — Immediate Action Required
              </p>
              <p style="margin:6px 0 0;color:{TEXT};font-size:13px">
                {res['recommendation']}
              </p>
            </div>
            """, unsafe_allow_html=True)
        elif risk == "Medium Risk":
            st.markdown(f"""
            <div style="background:{AMBER}18;border:1px solid {AMBER}55;border-left:4px solid {AMBER};
                        border-radius:8px;padding:14px 18px;margin-top:8px">
              <p style="margin:0;color:{AMBER};font-weight:700;font-size:14px">
                🟡  Medium Risk — Monitor Closely
              </p>
              <p style="margin:6px 0 0;color:{TEXT};font-size:13px">
                {res['recommendation']}
              </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:{GREEN}18;border:1px solid {GREEN}55;border-left:4px solid {GREEN};
                        border-radius:8px;padding:14px 18px;margin-top:8px">
              <p style="margin:0;color:{GREEN};font-weight:700;font-size:14px">
                🟢  Low Risk — No Immediate Action Needed
              </p>
              <p style="margin:6px 0 0;color:{TEXT};font-size:13px">
                {res['recommendation']}
              </p>
            </div>
            """, unsafe_allow_html=True)