import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load cleaned hourly dataset
data = pd.read_csv("data/hour_cleaned.csv")

# Select input features
features = [
    'season', 'yr', 'mnth', 'hr',
    'holiday', 'weekday', 'workingday',
    'weathersit', 'temp', 'atemp',
    'hum', 'windspeed'
]

X = data[features]
y = data['cnt']

# Split data chronologically: first 80% for training, last 20% for testing
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("CHRONOLOGICAL MODEL VALIDATION")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))
print("\nValidation completed successfully.")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))