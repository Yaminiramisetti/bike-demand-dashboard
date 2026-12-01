import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Dashboard page settings
st.set_page_config(
    page_title="Bike Demand Dashboard",
    page_icon="src/bike_icon.png",
    layout="wide"
)

# Dashboard title
st.title(" Bike-Sharing Demand Dashboard")

st.write(
    "Analyze bike rental demand, weather impact, "
    "and machine learning predictions."
)

st.success("Welcome to the Bike Demand Dashboard!")
# Load cleaned hourly dataset
from pathlib import Path

data_path = Path(__file__).resolve().parent.parent / "data" / "hour_cleaned.csv"

hourly_data = pd.read_csv(data_path)

# Calculate dashboard metrics
total_rentals = hourly_data['cnt'].sum()
average_rentals = hourly_data['cnt'].mean()
maximum_rentals = hourly_data['cnt'].max()

# Display metrics
st.subheader("Bike Rental Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Bike Rentals", f"{total_rentals:,}")
col2.metric("Average Hourly Rentals", f"{average_rentals:.2f}")
col3.metric("Highest Hourly Rentals", f"{maximum_rentals:,}")
# Hourly Bike Rental Demand
st.subheader("Hourly Bike Rental Demand")

hourly_average = hourly_data.groupby("hr")["cnt"].mean()

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(hourly_average.index, hourly_average.values, marker="o")

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Number of Bike Rentals")
ax.set_title("Average Bike Rentals by Hour")

ax.set_xticks(range(0, 24))
ax.grid(True)

st.pyplot(fig)

# Seasonal Bike Rental Demand
st.subheader("Seasonal Bike Rental Demand")

season_average = hourly_data.groupby("season")["cnt"].mean()

season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

season_average.index = season_average.index.map(season_names)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(season_average.index, season_average.values)

ax.set_xlabel("Season")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Average Bike Rentals by Season")

st.pyplot(fig)
# Weather Impact on Bike Rentals
st.subheader("Weather Impact on Bike Rentals")

weather_average = hourly_data.groupby("weathersit")["cnt"].mean()

weather_names = {
    1: "Clear",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Snow"
}

weather_average.index = weather_average.index.map(weather_names)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(weather_average.index, weather_average.values)

ax.set_xlabel("Weather Condition")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Weather Impact on Bike Demand")

plt.xticks(rotation=15)

st.pyplot(fig)# Temperature Impact on Bike Rentals
st.subheader("Temperature Impact on Bike Demand")

fig, ax = plt.subplots(figsize=(9, 5))

ax.scatter(
    hourly_data["temp"],
    hourly_data["cnt"],
    alpha=0.3
)

ax.set_xlabel("Temperature (Normalized)")
ax.set_ylabel("Number of Bike Rentals")
ax.set_title("Temperature vs Bike Rental Demand")

ax.grid(True)

st.pyplot(fig)
# Holiday Impact on Bike Rentals
st.subheader("Holiday Impact on Bike Demand")

holiday_average = hourly_data.groupby("holiday")["cnt"].mean()

holiday_names = {
    0: "Non-Holiday",
    1: "Holiday"
}

holiday_average.index = holiday_average.index.map(holiday_names)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(holiday_average.index, holiday_average.values)

ax.set_xlabel("Day Type")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Holiday vs Non-Holiday Bike Demand")

st.pyplot(fig)
# Working Day Impact on Bike Rentals
st.subheader("Working Day vs Non-Working Day Demand")

working_average = hourly_data.groupby("workingday")["cnt"].mean()

working_names = {
    0: "Non-Working Day",
    1: "Working Day"
}

working_average.index = working_average.index.map(working_names)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(working_average.index, working_average.values)

ax.set_xlabel("Day Type")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Working Day Impact on Bike Demand")

st.pyplot(fig)
# Weekday Bike Rental Demand
st.subheader("Bike Rental Demand by Weekday")

weekday_average = hourly_data.groupby("weekday")["cnt"].mean()

weekday_names = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday"
}

weekday_average.index = weekday_average.index.map(weekday_names)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(weekday_average.index, weekday_average.values)

ax.set_xlabel("Day of the Week")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Average Bike Rentals by Weekday")

st.pyplot(fig)# Monthly Bike Rental Demand
st.subheader("Bike Rental Demand by Month")

monthly_average = hourly_data.groupby("mnth")["cnt"].mean()

month_names = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
}

monthly_average.index = monthly_average.index.map(month_names)

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(monthly_average.index, monthly_average.values)

ax.set_xlabel("Month")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Average Bike Rentals by Month")

plt.xticks(rotation=45)

st.pyplot(fig)
# Humidity Impact on Bike Rentals
st.subheader("Humidity Impact on Bike Demand")

fig, ax = plt.subplots(figsize=(9, 5))

ax.scatter(
    hourly_data["hum"],
    hourly_data["cnt"],
    alpha=0.3
)

ax.set_xlabel("Humidity (Normalized)")
ax.set_ylabel("Number of Bike Rentals")
ax.set_title("Humidity vs Bike Rental Demand")

ax.grid(True)

st.pyplot(fig)
# Windspeed Impact on Bike Rentals
st.subheader("Windspeed Impact on Bike Demand")

fig, ax = plt.subplots(figsize=(9, 5))

ax.scatter(
    hourly_data["windspeed"],
    hourly_data["cnt"],
    alpha=0.3
)

ax.set_xlabel("Windspeed (Normalized)")
ax.set_ylabel("Number of Bike Rentals")
ax.set_title("Windspeed vs Bike Rental Demand")

ax.grid(True)

st.pyplot(fig)
# Correlation Heatmap
st.subheader("Correlation Between Different Factors")

correlation = hourly_data[
    ["temp", "atemp", "hum", "windspeed", "cnt"]
].corr()

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)

ax.set_title("Bike Demand Correlation Heatmap")

st.pyplot(fig)
# Casual vs Registered Users
st.subheader("Casual vs Registered Bike Users")

user_average = hourly_data[["casual", "registered"]].mean()

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    ["Casual Users", "Registered Users"],
    user_average.values
)

ax.set_xlabel("User Type")
ax.set_ylabel("Average Number of Rentals")
ax.set_title("Casual vs Registered Bike Rentals")

st.pyplot(fig)
# Daily Bike Rental Demand Trend
st.subheader("Daily Bike Rental Demand Trend")

daily_data = hourly_data.copy()

daily_data["dteday"] = pd.to_datetime(daily_data["dteday"])

daily_average = daily_data.groupby("dteday")["cnt"].sum()

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(daily_average.index, daily_average.values)

ax.set_xlabel("Date")
ax.set_ylabel("Total Daily Bike Rentals")
ax.set_title("Daily Bike Rental Demand Over Time")

ax.grid(True)

plt.xticks(rotation=45)

st.pyplot(fig)
# Statistical Analysis - ANOVA
from scipy.stats import f_oneway

st.subheader("Statistical Analysis: Seasonal ANOVA")

spring = hourly_data[hourly_data["season"] == 1]["cnt"]
summer = hourly_data[hourly_data["season"] == 2]["cnt"]
fall = hourly_data[hourly_data["season"] == 3]["cnt"]
winter = hourly_data[hourly_data["season"] == 4]["cnt"]

f_stat, p_value = f_oneway(
    spring,
    summer,
    fall,
    winter
)

st.write("F-statistic:", round(f_stat, 2))
st.write("P-value:", f"{p_value:.6f}")

if p_value < 0.05:
    st.success("There is a significant difference in bike demand across seasons.")
else:
    st.info("No statistically significant difference in bike demand across seasons.")
    # Linear Regression Analysis
from scipy.stats import linregress

st.subheader("Linear Regression: Temperature vs Bike Demand")

X = hourly_data["temp"]
Y = hourly_data["cnt"]

slope, intercept, r_value, p_value, std_err = linregress(X, Y)

st.write("Slope:", round(slope, 2))
st.write("Intercept:", round(intercept, 2))
st.write("Correlation (R):", round(r_value, 3))
st.write("P-value:", round(p_value, 6))

fig, ax = plt.subplots(figsize=(9, 5))

sns.regplot(
    x=X,
    y=Y,
    scatter_kws={"alpha": 0.2},
    line_kws={"color": "red"},
    ax=ax
)

ax.set_xlabel("Temperature (Normalized)")
ax.set_ylabel("Number of Bike Rentals")
ax.set_title("Temperature and Bike Demand Regression")

st.pyplot(fig)
# Machine Learning - Bike Demand Prediction
st.subheader("Machine Learning: Bike Demand Prediction")

model_path = Path(__file__).resolve().parent / "bike_demand_model.pkl"

model = joblib.load(model_path)

st.success("Machine learning model loaded successfully!")

# Prediction Input Section
st.subheader("Enter Details to Predict Bike Demand")

col1, col2 = st.columns(2)

with col1:
    season_names={"spring":1,
                  "summer":2,
                  "fall":3,
                  "winter":4}
    selected_season  = st.selectbox("season",["spring","summer","fall","winter"])
    season =season_names[selected_season]
    

    year_names = {  
    "2011": 0,
    "2012": 1}
    selected_year = st.selectbox(
    "Year",
    ["2011", "2012"])
    year = year_names[selected_year]
    month = st.slider("Month", 1, 12, 6)
    hour = st.slider("Hour", 0, 23, 12)
    holiday = st.selectbox("Holiday", [0, 1])

with col2:
    weekday = st.slider("Weekday", 0, 6, 3)
    workingday = st.selectbox("Working Day", [0, 1])
    weather = st.selectbox("Weather Condition", [1, 2, 3, 4])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5)
    feels_like = st.slider("Feels-like Temperature", 0.0, 1.0, 0.5)
    humidity = st.slider("Humidity", 0.0, 1.0, 0.5)
    windspeed = st.slider("Windspeed", 0.0, 1.0, 0.2)


# Predict Bike Rental Demand
if st.button("Predict Bike Demand"):

    input_data = pd.DataFrame([{
        "season": season,
        "yr": year,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weather,
        "temp": temperature,
        "atemp": feels_like,
        "hum": humidity,
        "windspeed": windspeed
    }])

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Number of Bike Rentals: {max(0, round(prediction[0]))}"
    )
    # Machine Learning Model Performance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.subheader("Machine Learning Model Performance")

features = [
    "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"
]

X = hourly_data[features]
y = hourly_data["cnt"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_test_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_test_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
r2 = r2_score(y_test, y_test_pred)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("R² Score", f"{r2:.3f}")
# Feature Importance Analysis
st.subheader("Factors Affecting Bike Rental Demand")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    ax=ax
)

ax.set_title("Feature Importance in Bike Demand Prediction")
ax.set_xlabel("Importance Score")
ax.set_ylabel("Factors")

st.pyplot(fig)
# Interactive Season Filter
st.subheader("Explore Bike Demand by Season")

season_options = {
    "Spring": 1,
    "Summer": 2,
    "Fall": 3,
    "Winter": 4
}

selected_season = st.selectbox(
    "Select a Season",
    list(season_options.keys())
)

season_number = season_options[selected_season]

filtered_data = hourly_data[
    hourly_data["season"] == season_number
]

st.write("Total Rentals:", int(filtered_data["cnt"].sum()))

season_hourly = filtered_data.groupby("hr")["cnt"].mean()

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(season_hourly.index, season_hourly.values, marker="o")

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Bike Rentals")
ax.set_title(f"Hourly Bike Demand - {selected_season}")

ax.set_xticks(range(24))
ax.grid(True)

st.pyplot(fig)
# Interactive Hour Filter
st.subheader("Explore Bike Demand by Time")

selected_hours = st.slider(
    "Select Hour Range",
    min_value=0,
    max_value=23,
    value=(6, 18)
)

start_hour, end_hour = selected_hours

filtered_hours = hourly_data[
    (hourly_data["hr"] >= start_hour) &
    (hourly_data["hr"] <= end_hour)
]

hour_demand = filtered_hours.groupby("hr")["cnt"].mean()

st.write(
    "Average Bike Rentals:",
    round(filtered_hours["cnt"].mean(), 2)
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(hour_demand.index, hour_demand.values)

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Bike Demand for Selected Hours")

st.pyplot(fig)
# Interactive Weather Filter
st.subheader("Explore Bike Demand by Weather")

weather_options = {
    "Clear": 1,
    "Mist / Cloudy": 2,
    "Light Rain / Snow": 3,
    "Heavy Rain / Snow": 4
}

selected_weather = st.selectbox(
    "Select Weather Condition",
    list(weather_options.keys())
)

weather_number = weather_options[selected_weather]

weather_filtered = hourly_data[
    hourly_data["weathersit"] == weather_number
]

st.write(
    "Average Bike Rentals:",
    round(weather_filtered["cnt"].mean(), 2)
)

st.write(
    "Total Bike Rentals:",
    int(weather_filtered["cnt"].sum())
)# Interactive Month Filter
st.subheader("Explore Bike Demand by Month")

month_names = {
    1: "January", 2: "February", 3: "March",
    4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September",
    10: "October", 11: "November", 12: "December"
}

selected_month = st.selectbox(
    "Select Month",
    list(month_names.keys()),
    format_func=lambda x: month_names[x]
)

month_filtered = hourly_data[
    hourly_data["mnth"] == selected_month
]

st.write("Total Rentals:", int(month_filtered["cnt"].sum()))
st.write("Average Hourly Rentals:", round(month_filtered["cnt"].mean(), 2))
# Interactive Weekday Filter
st.subheader("Explore Bike Demand by Weekday")

weekday_names = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday"
}

selected_weekday = st.selectbox(
    "Select Weekday",
    list(weekday_names.keys()),
    format_func=lambda x: weekday_names[x]
)

weekday_filtered = hourly_data[
    hourly_data["weekday"] == selected_weekday
]

st.write(
    "Total Rentals:",
    int(weekday_filtered["cnt"].sum())
)

st.write(
    "Average Hourly Rentals:",
    round(weekday_filtered["cnt"].mean(), 2)
)
# Dashboard Sidebar
st.sidebar.title("Bike Demand Dashboard")

st.sidebar.write("Project Information")

st.sidebar.markdown("""
**Project:** Bike-Sharing Demand Analysis

**Main Features:**
- Demand Analysis
- Weather Impact
- Seasonal Analysis
- Statistical Analysis
- Machine Learning Prediction

**Technology Used:**
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
""")

st.sidebar.info(
    "This dashboard analyzes bike rental demand "
    "and predicts future demand using machine learning."
)
st.title("Bike-Sharing Demand Dashboard")
st.markdown("""
This dashboard analyzes bike-sharing demand using historical
rental data, weather conditions, and seasonal patterns.

It also uses machine learning to predict bike rental demand.
""")
# Project Highlights
st.header("Project Highlights")

st.write("""
- Bike rental demand changes throughout the day.
- Weather conditions influence bike rental demand.
- Seasonal patterns affect the number of rentals.
- Machine learning helps predict bike rental demand.
""")
# Dataset Information
st.divider()
st.subheader("Dataset Information")

st.write("""
Dataset: UCI Bike Sharing Dataset

Source: University of California, Irvine (UCI)

The dataset contains hourly and daily bike rental records,
including weather conditions, seasons, and user information.
""")

st.caption("Project developed using Python and Streamlit.")
# Download Cleaned Dataset
st.divider()
st.subheader("Download Dataset")

csv_data = hourly_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Hourly Bike Data",
    data=csv_data,
    file_name="hourly_bike_data.csv",
    mime="text/csv"
)
# Dashboard Footer
st.divider()

st.markdown(
    "<div style='text-align: center;'>"
    "<p>Bike-Sharing Demand Dashboard</p>"
    "<p>Developed using Python, Machine Learning and Streamlit</p>"
    "<p>Academic Project | 2026</p>"
    "</div>",
    unsafe_allow_html=True
)


