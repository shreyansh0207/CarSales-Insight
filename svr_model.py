# =====================================================
# 🧠 SVR MODEL FOR PREDICTING SALES OR PRODUCT OUTPUT
# =====================================================

# Import all required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# ============ STEP 1: LOAD THE DATA ============
# Make sure 'sales data file.csv' is in the same folder as this Python file
data = pd.read_csv("sales data file.csv")

# Show data preview and column names
print("\n===== Data Preview =====")
print(data.head())
print("\n===== Columns =====")
print(data.columns)

# ============ STEP 2: HANDLE MISSING VALUES (if any) ============
data = data.dropna()

# ============ STEP 3: SELECT FEATURES AND TARGET ============
# ✅ Automatically detect numeric columns
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

# Use all columns except the last as features, and last column as target
X = data[numeric_cols[:-1]]
y = data[numeric_cols[-1]]

print(f"\nUsing Features: {list(X.columns)}")
print(f"Target: {y.name}")

# ============ STEP 4: SPLIT DATA ============
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============ STEP 5: SCALE THE DATA ============
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

# ============ STEP 6: TRAIN THE SVR MODEL ============
svr = SVR(kernel='rbf')
svr.fit(X_train_scaled, y_train_scaled)

# ============ STEP 7: MAKE PREDICTIONS ============
y_pred_scaled = svr.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))

# ============ STEP 8: EVALUATE MODEL ============
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== Model Performance =====")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# ============ STEP 9: PREDICT NEW VALUE ============
# Example: predict for first row in dataset (you can edit this part)
sample_input = X.iloc[0].values.reshape(1, -1)
sample_input_scaled = scaler_X.transform(sample_input)
pred_scaled = svr.predict(sample_input_scaled)
pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))

print("\n===== Example Prediction =====")
print(f"Input Values: {list(X.iloc[0])}")
print(f"Predicted Output ({y.name}): {pred[0][0]:.2f}")
