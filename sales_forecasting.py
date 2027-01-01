# ============================================================
# FUTURE INTERNS - MACHINE LEARNING INTERNSHIP
# TASK 1: SALES AND DEMAND FORECASTING
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ============================================================
# 1. DATASET CREATION
# ============================================================

data = {
    "Month": [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ],

    "Sales": [
        12000, 13500, 12800, 15000,
        16000, 15500, 17000, 18000,
        17500, 19000, 20000, 21000
    ]
}

df = pd.DataFrame(data)

print("\n========== SALES DATASET ==========")
print(df)

df.to_csv("sales_data.csv", index=False)

# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

df["Month_Number"] = range(1, 13)

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n========== SALES STATISTICS ==========")
print(df["Sales"].describe())

# Sales visualization

plt.figure(figsize=(10, 5))

plt.plot(
    df["Month_Number"],
    df["Sales"],
    marker="o",
    linewidth=2
)

plt.title("Monthly Sales Analysis")
plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.xticks(range(1, 13))
plt.grid(True)

plt.savefig("sales_analysis.png")
plt.show()

# ============================================================
# 4. FEATURE SELECTION
# ============================================================

X = df[["Month_Number"]]
y = df["Sales"]

# ============================================================
# 5. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)

# ============================================================
# 6. MODEL TRAINING
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\n========== MODEL TRAINED SUCCESSFULLY ==========")

# ============================================================
# 7. SALES PREDICTION
# ============================================================

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": np.round(y_pred, 2)
})

print("\n========== PREDICTION RESULTS ==========")
print(results)

# ============================================================
# 8. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# ============================================================
# 9. FUTURE SALES FORECASTING
# ============================================================

future_months = pd.DataFrame({
    "Month_Number": [13, 14, 15, 16, 17, 18]
})

future_predictions = model.predict(future_months)

forecast = pd.DataFrame({
    "Month_Number": future_months["Month_Number"],
    "Predicted_Sales": np.round(future_predictions, 2)
})

print("\n========== FUTURE SALES FORECAST ==========")
print(forecast)

forecast.to_csv("future_sales_forecast.csv", index=False)

# ============================================================
# 10. FORECAST VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    df["Month_Number"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.plot(
    future_months["Month_Number"],
    future_predictions,
    marker="s",
    linestyle="--",
    label="Forecasted Sales"
)

plt.title("Sales and Demand Forecasting")
plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.savefig("sales_forecast.png")
plt.show()

# ============================================================
# 11. FINAL RESULT
# ============================================================

print("\n======================================")
print("SALES FORECASTING PROJECT COMPLETED")
print("======================================")

print("Dataset saved successfully.")
print("Sales analysis graph saved.")
print("Future forecast saved.")
print("Model evaluation completed.")
