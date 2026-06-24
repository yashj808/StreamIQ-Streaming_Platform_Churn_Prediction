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

---

## ☁️ Deployment

### Option 1 — Streamlit Community Cloud (Fastest)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, main file `app.py`.
4. Click **Deploy**. Done.

### Option 2 — Docker (Render / Railway / Cloud Run)

```bash
# Build the image
docker build -t streamiq .

# Run locally
docker run -p 8501:8501 streamiq
```

**Deploy to Google Cloud Run:**
```bash
gcloud run deploy streamiq \
  --source . \
  --port 8501 \
  --allow-unauthenticated \
  --session-affinity
```

**Deploy to Render:**
1. Create a **Web Service** → select Docker runtime.
2. Connect your GitHub repo.
3. Render auto-detects the `Dockerfile` and deploys.

### Option 3 — Virtual Machine (AWS EC2 / DigitalOcean)

```bash
# On the server, clone and build
git clone https://github.com/yashj808/StreamIQ-Streaming_Platform_Churn_Prediction.git
cd StreamIQ-Streaming_Platform_Churn_Prediction
docker build -t streamiq .
docker run -d -p 8501:8501 --restart=unless-stopped --name streamiq streamiq
```

For production, place behind Nginx with WebSocket support and enable SSL via Certbot:
```nginx
location / {
    proxy_pass http://127.0.0.1:8501;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
}
```

---

## 📁 Project Structure

```
StreamIQ/
├── app.py                          # Streamlit dashboard (642 lines)
├── train_model.py                  # XGBoost training pipeline with hyperparameter tuning
├── predict.py                      # Inference service with feature engineering
├── analyze_data.py                 # Exploratory data analysis script
├── requirements.txt                # Pinned Python dependencies
├── Dockerfile                      # Production container with healthcheck
├── .dockerignore                   # Docker build exclusions
├── .streamlit/
│   └── config.toml                 # Streamlit server & theme configuration
├── artifacts/
│   ├── model.pkl                   # Trained XGBoost pipeline
│   ├── metrics.json                # Model performance metrics & feature list
│   ├── chart_roc.png               # ROC curve
│   ├── chart_cm.png                # Confusion matrix
│   ├── chart_fi.png                # Feature importance (top 20)
│   └── chart[1-5].png              # Exploratory analytics charts
└── streaming_user_analytics.csv    # Dataset (~1.5 MB, 15K+ records)
```

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit, Matplotlib, Seaborn
- **ML:** XGBoost, Scikit-learn (MinMaxScaler, OneHotEncoder, RandomizedSearchCV)
- **Data:** Pandas, NumPy
- **Deployment:** Docker, Streamlit Cloud
- **Font:** DM Sans + DM Mono (Google Fonts)

---

## 📊 Model Details

| Metric | Value |
|---|---|
| Algorithm | XGBoost with `scale_pos_weight` for class imbalance |
| Tuning | RandomizedSearchCV (20 iterations, 3-fold stratified CV) |
| Threshold | Auto-tuned via F1 sweep (0.20–0.70) |
| Features | 21 numeric + 8 categorical (29 after one-hot encoding) |

---

## 📄 License

This project is for educational and demonstration purposes.
