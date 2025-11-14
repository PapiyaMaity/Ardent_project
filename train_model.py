# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from xgboost import XGBClassifier
import joblib

# =======================
# 1. Load dataset
# =======================
# Replace with your dataset path (e.g., "default_credit_card_clients.csv")
df = pd.read_csv("default_credit_card_clients.csv")

# Rename target column if needed
df.rename(columns={'default.payment.next.month': 'default'}, inplace=True)

# =======================
# 2. Select features
# =======================
features = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0']
X = df[features]
y = df['default']

# =======================
# 3. Handle class imbalance
# =======================
df_balanced = pd.concat([
    df[df['default'] == 0],
    resample(df[df['default'] == 1],
             replace=True,
             n_samples=len(df[df['default'] == 0]),
             random_state=42)
])

X = df_balanced[features]
y = df_balanced['default']

# =======================
# 4. Split & scale
# =======================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =======================
# 5. Train XGBoost model
# =======================
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train_scaled, y_train)

# =======================
# 6. Save model & scaler
# =======================
joblib.dump(model, "credit_model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("✅ Model and scaler saved successfully!")
