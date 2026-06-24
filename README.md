# 📡 StreamIQ — Churn Intelligence Dashboard

> A professional dark-theme BI dashboard for streaming platform analytics and real-time churn prediction, powered by XGBoost and Streamlit.

---

## ✨ Features

| Feature | Description |
|---|---|
| **KPI Dashboard** | Real-time metrics for user retention, churn rate, and model performance |
| **Interactive Analytics** | Filterable charts by plan, region, device, and churn status |
| **ML Prediction Engine** | XGBoost classifier with automated hyperparameter tuning and threshold optimization |
| **Single User Prediction** | Fill in a user profile → get churn probability, risk level, and actionable recommendation |
| **Feature Engineering** | 9 engineered features (engagement score, inactivity flags, value-for-money signals) |
| **Model Evaluation** | ROC curve, confusion matrix, feature importance, and full classification report |

---

## 🚀 Quick Start (Local)

### Prerequisites
- Python 3.10+

### Setup

```bash
# Clone the repository
git clone https://github.com/yashj808/StreamIQ-Streaming_Platform_Churn_Prediction.git
cd StreamIQ-Streaming_Platform_Churn_Prediction

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

The dashboard opens at [http://localhost:8501](http://localhost:8501).

> **Note:** Model artifacts are pre-trained and included in `artifacts/`. To retrain, click the **🔄 Retrain Model** button in the sidebar, or run `python train_model.py`.
