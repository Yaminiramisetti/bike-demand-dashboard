import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Load hourly dataset
data = pd.read_csv("data/hour.csv")

# Display first five rows
print(data.head())
print(data.info())
print(data.isnull().sum())
# Check duplicate records
print("Duplicate rows:", data.duplicated().sum())
# Display all column names
print("Dataset Columns:", data.columns.tolist())
# Convert date column
data['dteday'] = pd.to_datetime(data['dteday'])

print("Date column format:", data['dteday'].dtype)
print(data.dtypes)
# Statistical summary of hourly data
print(data.describe())
# Load daily dataset
day_data = pd.read_csv("data/day.csv")

# Display first five daily records
print("\nDAILY DATASET:")
print(day_data.head())
# Check daily dataset information
print("\nDAILY DATASET INFORMATION:")
print(day_data.info())

# Check missing values
print("\nMissing values in daily data:")
print(day_data.isnull().sum())
# Check duplicate records in daily dataset
print("Daily duplicate rows:", day_data.duplicated().sum())
# Convert daily date column
day_data['dteday'] = pd.to_datetime(day_data['dteday'])

print("Daily date format:", day_data['dteday'].dtype)
# Check daily dataset column types
print("\nDaily Dataset Data Types:")
print(day_data.dtypes)
# Statistical summary of daily data
print("\nDAILY DATASET STATISTICS:")
print(day_data.describe())
# Create copies for data cleaning
hour_clean = data.copy()
day_clean = day_data.copy()

# Remove duplicate rows
hour_clean = hour_clean.drop_duplicates()
day_clean = day_clean.drop_duplicates()

# Check missing values after removing duplicates
print("\nHOURLY DATA AFTER CLEANING:")
print(hour_clean.isnull().sum())

print("\nDAILY DATA AFTER CLEANING:")
print(day_clean.isnull().sum())
print("Hourly missing values:", hour_clean.isnull().sum().sum())

print("Daily missing values:", day_clean.isnull().sum().sum())
print("Hourly records after cleaning:", len(hour_clean))
print("Daily records after cleaning:", len(day_clean))
# Check categorical values
columns = ['season', 'yr', 'mnth', 'hr',
           'holiday', 'weekday', 'workingday', 'weathersit']

for col in columns:
    print(col, ":", sorted(hour_clean[col].unique()))
    # Check categorical values in daily dataset
columns = ['season', 'yr', 'mnth', 'holiday',
           'weekday', 'workingday', 'weathersit']

for col in columns:
    print(col, ":", sorted(day_clean[col].unique()))
    # Check numerical ranges in hourly data
print("Hourly numerical summary:")
print(hour_clean[['temp', 'atemp', 'hum', 'windspeed', 'cnt']].describe())
# Check numerical ranges in daily data
print("\nDaily numerical summary:")
print(day_clean[['temp', 'atemp', 'hum', 'windspeed', 'cnt']].describe())
# Validate hourly dataset
print("Hourly data validation:")

for col in ['temp', 'atemp', 'hum', 'windspeed']:
    print(col, ":", hour_clean[col].between(0, 1).all())

print("Bike count valid:", (hour_clean['cnt'] >= 0).all())

# Validate daily dataset
print("\nDaily data validation:")

for col in ['temp', 'atemp', 'hum', 'windspeed']:
    print(col, ":", day_clean[col].between(0, 1).all())

print("Bike count valid:", (day_clean['cnt'] >= 0).all())
# Save cleaned datasets
hour_clean.to_csv("data/hour_cleaned.csv", index=False)
day_clean.to_csv("data/day_cleaned.csv", index=False)

print("Cleaned datasets saved successfully!")
# Average bike rentals by hour
hourly_demand = hour_clean.groupby('hr')['cnt'].mean()

print("\nAverage Bike Demand by Hour:")
print(hourly_demand)

print("\nPeak Demand Hour:", hourly_demand.idxmax())
print("Lowest Demand Hour:", hourly_demand.idxmin())
# Visualize average bike demand by hour
plt.figure(figsize=(10, 5))

hourly_demand.plot(kind='bar')

plt.title("Average Bike Rentals by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Number of Rentals")
plt.xticks(rotation=0)
plt.grid(axis='y')

plt.tight_layout()
plt.savefig("docs/hourly_demand.png")
plt.show()
# Average bike rentals by season
season_demand = hour_clean.groupby('season')['cnt'].mean()

print("\nAverage Bike Demand by Season:")
print(season_demand)

print("\nHighest Demand Season:", season_demand.idxmax())
print("\n========== SEASONAL ANALYSIS ==========")

season_demand = hour_clean.groupby('season')['cnt'].mean()

print(season_demand)
print("Highest Demand Season:", season_demand.idxmax())# Visualize average bike demand by season
plt.figure(figsize=(8, 5))

season_demand.plot(kind='bar')

plt.title("Average Bike Rentals by Season")
plt.xlabel("Season (1-Spring, 2-Summer, 3-Fall, 4-Winter)")
plt.ylabel("Average Bike Rentals")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("docs/seasonal_demand.png")
plt.show()
# Temperature and bike demand analysis
temp_demand = hour_clean.groupby('temp')['cnt'].mean()

print("\nTemperature vs Bike Demand:")
print(temp_demand.head(10))

print("\nCorrelation between temperature and demand:")
print(hour_clean['temp'].corr(hour_clean['cnt']))
# Temperature vs Bike Demand graph
plt.figure(figsize=(8, 5))

sns.scatterplot(data=hour_clean, x='temp', y='cnt', alpha=0.3)

plt.title("Impact of Temperature on Bike Demand")
plt.xlabel("Normalized Temperature")
plt.ylabel("Number of Bike Rentals")

plt.tight_layout()
plt.savefig("docs/temperature_demand.png")
plt.show()
# Average bike demand by weather situation
weather_demand = hour_clean.groupby('weathersit')['cnt'].mean()

print("\n========== WEATHER ANALYSIS ==========")
print("Average Bike Demand by Weather:")
print(weather_demand)

print("\nHighest Demand Weather Situation:", weather_demand.idxmax())
# Average bike demand on holidays
holiday_demand = hour_clean.groupby('holiday')['cnt'].mean()

print("\n========== HOLIDAY ANALYSIS ==========")
print("Average Bike Demand:")
print(holiday_demand)

print("\nHoliday: 0 = No, 1 = Yes")
# Compare working days and non-working days
workingday_demand = hour_clean.groupby('workingday')['cnt'].mean()

print("\n========== WORKING DAY ANALYSIS ==========")
print("Average Bike Demand:")
print(workingday_demand)

print("\n0 = Non-working day, 1 = Working day")
# Average bike demand by weekday
weekday_demand = hour_clean.groupby('weekday')['cnt'].mean()

print("\n WEEKDAY ANALYSIS")
print("Average Bike Demand by Weekday:")
print(weekday_demand)

print("\nHighest Demand Weekday:", weekday_demand.idxmax())
# Weekday demand visualization
plt.figure(figsize=(8, 5))

weekday_demand.plot(kind='bar')

plt.title("Average Bike Rentals by Weekday")
plt.xlabel("Weekday (0 = Sunday, 6 = Saturday)")
plt.ylabel("Average Number of Rentals")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("docs/weekday_demand.png")
plt.show()
# Average bike demand by month
monthly_demand = hour_clean.groupby('mnth')['cnt'].mean()

print("\n........MONTHLY ANALYSIS .......")
print("Average Bike Demand by Month:")
print(monthly_demand)

print("\nHighest Demand Month:", monthly_demand.idxmax())
# Monthly demand visualization
plt.figure(figsize=(9, 5))

monthly_demand.plot(kind='bar')

plt.title("Average Bike Rentals by Month")
plt.xlabel("Month (1 = January, 12 = December)")
plt.ylabel("Average Number of Rentals")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("docs/monthly_demand.png")
plt.show()
# Humidity and bike demand analysis
humidity_demand = hour_clean.groupby('hum')['cnt'].mean()

print("\n== HUMIDITY ANALYSIS==")
print("Correlation between Humidity and Bike Demand:")
print(hour_clean['hum'].corr(hour_clean['cnt']))
# Humidity vs bike demand graph
plt.figure(figsize=(8, 5))

sns.scatterplot(data=hour_clean, x='hum', y='cnt', alpha=0.3)

plt.title("Impact of Humidity on Bike Demand")
plt.xlabel("Normalized Humidity")
plt.ylabel("Number of Bike Rentals")

plt.tight_layout()
plt.savefig("docs/humidity_demand.png")
plt.show()
# Wind speed and bike demand analysis
windspeed_demand = hour_clean.groupby('windspeed')['cnt'].mean()

print("\n== WIND SPEED ANALYSIS ==")
print("Correlation between Wind Speed and Bike Demand:")
print(hour_clean['windspeed'].corr(hour_clean['cnt']))
# Wind speed vs bike demand graph
plt.figure(figsize=(8, 5))

sns.scatterplot(data=hour_clean, x='windspeed', y='cnt', alpha=0.3)

plt.title("Impact of Wind Speed on Bike Demand")
plt.xlabel("Normalized Wind Speed")
plt.ylabel("Number of Bike Rentals")

plt.tight_layout()
plt.savefig("docs/windspeed_demand.png")
plt.show()
# Correlation analysis
correlation_data = hour_clean[
    ['temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt']
]

correlation_matrix = correlation_data.corr()

print("\n....... CORRELATION MATRIX ........")
print(correlation_matrix)

# Create correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Correlation Heatmap of Bike Demand Factors")
plt.tight_layout()
plt.savefig("docs/correlation_heatmap.png")
plt.show()
# Compare casual and registered users
user_demand = hour_clean[['casual', 'registered']].mean()

print("\n..... USER TYPE ANALYSIS ......")
print("Average Casual Users:", user_demand['casual'])
print("Average Registered Users:", user_demand['registered'])

# Create comparison graph
plt.figure(figsize=(7, 5))

user_demand.plot(kind='bar')

plt.title("Average Casual vs Registered Bike Users")
plt.xlabel("User Type")
plt.ylabel("Average Number of Rentals")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("docs/user_type_comparison.png")
plt.show()
# Daily bike demand analysis
daily_demand = day_clean['cnt']

print("\n...DAILY DEMAND ANALYSIS ...")
print("Average Daily Rentals:", daily_demand.mean())
print("Maximum Daily Rentals:", daily_demand.max())
print("Minimum Daily Rentals:", daily_demand.min())
print("Standard Deviation:", daily_demand.std())
# Daily bike demand visualization
plt.figure(figsize=(12, 5))

plt.plot(day_clean['dteday'], day_clean['cnt'])

plt.title("Daily Bike Rental Demand Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Bike Rentals")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("docs/daily_demand.png")
plt.show()
# ANOVA test for bike demand across seasons
from scipy.stats import f_oneway

spring = day_clean[day_clean['season'] == 1]['cnt']
summer = day_clean[day_clean['season'] == 2]['cnt']
fall = day_clean[day_clean['season'] == 3]['cnt']
winter = day_clean[day_clean['season'] == 4]['cnt']

f_stat, p_value = f_oneway(spring, summer, fall, winter)

print("\n..... ANOVA ANALYSIS .....")
print("F-statistic:", f_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Result: Bike demand differs significantly across seasons.")
else:
    print("Result: No statistically significant seasonal difference found.")
# Linear Regression Analysis

from scipy.stats import linregress

X = hour_clean['temp']
Y = hour_clean['cnt']

slope, intercept, r_value, p_value, std_err = linregress(X, Y)

print("\n== LINEAR REGRESSION ANALYSIS ==")
print("Slope:", slope)
print("Intercept:", intercept)
print("R-squared:", r_value ** 2)
print("P-value:", p_value)
 # Linear Regression Visualization
 # plt.figure(figsize=(8, 5))
sns.regplot(
    data=hour_clean,
    x='temp',
    y='cnt',
    scatter_kws={'alpha': 0.2},
    line_kws={'color': 'red'}
)

plt.title("Linear Regression: Temperature vs Bike Demand")
plt.xlabel("Normalized Temperature")
plt.ylabel("Number of Bike Rentals")

plt.tight_layout()
plt.savefig("docs/linear_regression.png")
plt.show()# Machine Learning Data Preparation

from sklearn.model_selection import train_test_split

# Select input features
features = [
    'season', 'yr', 'mnth', 'hr',
    'holiday', 'weekday', 'workingday',
    'weathersit', 'temp', 'atemp',
    'hum', 'windspeed'
]

X = hour_clean[features]
y = hour_clean['cnt']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n .. MACHINE LEARNING DATA PREPARATION ..")
print("Total records:", len(hour_clean))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of input features:", X_train.shape[1])
# Train Random Forest Model

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\n.... MODEL TRAINING ....")
print("Random Forest Model trained successfully!")
# Make predictions using trained model

y_pred = model.predict(X_test)

print("\n..... BIKE DEMAND PREDICTIONS .....")

print("Actual Bike Rentals:")
print(y_test.head(10).values)

print("\nPredicted Bike Rentals:")
print(y_pred[:10])
# Evaluate Machine Learning Model

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n.... MODEL EVALUATION ....")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)
# Actual vs Predicted Bike Demand Graph

plt.figure(figsize=(10, 5))

plt.scatter(y_test, y_pred, alpha=0.4)

plt.xlabel("Actual Bike Rentals")
plt.ylabel("Predicted Bike Rentals")
plt.title("Actual vs Predicted Bike Demand")

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.tight_layout()
plt.savefig("docs/actual_vs_predicted.png")
plt.show()
# Feature Importance Analysis

importance = model.feature_importances_

feature_importance = pd.Series(
    importance,
    index=features
).sort_values(ascending=False)

print("\n... FEATURE IMPORTANCE ...")
print(feature_importance)

# Create feature importance graph
plt.figure(figsize=(9, 6))

feature_importance.plot(kind='bar')

plt.title("Important Factors Affecting Bike Demand")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("docs/feature_importance.png")
plt.show()
# Save the trained machine learning model

import joblib

joblib.dump(model, "src/bike_demand_model.pkl")

print("\n... MODEL SAVING ....")
print("Machine Learning Model saved successfully!")
