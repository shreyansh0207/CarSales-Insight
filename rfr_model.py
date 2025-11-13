# =====================================================
# 🌲 RANDOM FOREST REGRESSOR MODEL
# =====================================================

# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ============ STEP 1: LOAD THE DATA ============
data = pd.read_csv("sales data file.csv")

print("\n===== Data Preview =====")
print(data.head())
print("\n===== Columns =====")
print(data.columns)

# ============ STEP 2: HANDLE MISSING VALUES ============
data = data.dropna()

# ============ STEP 3: SELECT FEATURES AND TARGET ============
# Automatically select numeric columns
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

# Use all columns except last as features, last column as target
X = data[numeric_cols[:-1]]
y = data[numeric_cols[-1]]

print(f"\nUsing Features: {list(X.columns)}")
print(f"Target: {y.name}")

# ============ STEP 4: SPLIT DATA ============
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# (No scaling needed for Random Forests, but we can use it if values differ too much)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============ STEP 5: TRAIN RANDOM FOREST REGRESSOR ============
rfr = RandomForestRegressor(
    n_estimators=100,   # number of trees
    random_state=42,
    max_depth=None,     # trees grow fully
)
rfr.fit(X_train_scaled, y_train)

# ============ STEP 6: PREDICTIONS ============
y_pred = rfr.predict(X_test_scaled)

# ============ STEP 7: MODEL EVALUATION ============
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== Model Performance =====")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# ============ STEP 8: EXAMPLE PREDICTION ============
sample_input = X.iloc[0].values.reshape(1, -1)
sample_input_scaled = scaler.transform(sample_input)
pred = rfr.predict(sample_input_scaled)

print("\n===== Example Prediction =====")
print(f"Input Values: {list(X.iloc[0])}")
print(f"Predicted Output ({y.name}): {pred[0]:.2f}")
