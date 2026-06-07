# StreamIQ — Churn Intelligence Dashboard

Professional dark-theme BI application for streaming service analytics and churn prediction.

## Features
- **Real-time Metrics**: KPI overview of user retention and revenue.
- **Advanced Analytics**: Interactive charts for behavior analysis.
- **Predictive Intelligence**: XGBoost model for individual churn risk assessment.
- **Automated Recommendations**: Actionable insights based on risk levels.

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model** (Optional, artifacts are included):
   ```bash
   python train_model.py
   ```

3. **Run the dashboard**:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py`: Streamlit dashboard implementation.
- `train_model.py`: Model training pipeline and artifact generation.
- `predict.py`: Inference service for churn risk prediction.
- `artifacts/`: Model weights, metrics, and generated charts.
- `streaming_user_analytics.csv`: Dataset used for training and analysis.
