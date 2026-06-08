import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('streaming_user_analytics.csv')
df['target'] = (df['churn_status'] == 'Cancelled').astype(int)

# Identify categorical columns
cat_cols = df.select_dtypes(include=['object']).columns

# Encode categorical columns for correlation analysis
df_encoded = df.copy()
for col in cat_cols:
    if col not in ['user_id', 'churn_status', 'subscription_start_date', 'subscription_end_date', 'date_watched']:
        df_encoded[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Correlation with target
correlations = df_encoded.corr()['target'].sort_values(ascending=False)
print("Correlations with target:")
print(correlations)

# Check subscription_end_date
print("\nSubscription End Date null count for Active users:")
print(df[df['churn_status'] == 'Active']['subscription_end_date'].isna().sum())
print("\nSubscription End Date null count for Cancelled users:")
print(df[df['churn_status'] == 'Cancelled']['subscription_end_date'].isna().sum())

# Sample of subscription_end_date for cancelled users
print("\nSample subscription_end_date for Cancelled users:")
print(df[df['churn_status'] == 'Cancelled']['subscription_end_date'].head())
