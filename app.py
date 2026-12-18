
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import date

# Page configuration
st.set_page_config(
    page_title="Bike Rental Prediction",
    page_icon="🚲",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("Bike_Rental_Best_Model.joblib")

model_data = load_model()
model = model_data["model"]
feature_columns = model_data["feature_columns"]

# Title
st.title("🚲 Bike Rental Demand Prediction")
st.markdown(
    "Predict hourly bike rental demand using Machine Learning."
)

st.divider()

# Sidebar
st.sidebar.title("About Project")
st.sidebar.info("""
Bike Rental Prediction

Machine Learning Algorithm:
Gradient Boosting Regression

Problem Type:
Regression

Target:
Hourly Bike Rentals
""")

# Input section
st.header("Enter Prediction Details")

col1, col2 = st.columns(2)

with col1:
    selected_date = st.date_input(
        "Select Date",
        value=date(2012, 6, 15),
        min_value=date(2011, 1, 1),
        max_value=date(2012, 12, 31)
    )

    hour = st.slider("Hour", 0, 23, 8)

    season = st.selectbox(
        "Season",
        ["Spring", "Summer", "Fall", "Winter"]
    )

    weather = st.selectbox(
        "Weather Condition",
        ["Clear", "Mist", "Light Snow", "Heavy Rain"]
    )

    holiday = st.selectbox(
        "Holiday",
        ["No", "Yes"]
    )

    workingday = st.selectbox(
        "Working Day",
        ["Yes", "No"]
    )

with col2:
    temp = st.slider(
        "Temperature (Normalized)",
        0.0, 1.0, 0.50
    )

    atemp = st.slider(
        "Feels Like Temperature (Normalized)",
        0.0, 1.0, 0.48
    )

    humidity = st.slider(
        "Humidity (Normalized)",
        0.0, 1.0, 0.60
    )

    windspeed = st.slider(
        "Windspeed (Normalized)",
        0.0, 1.0, 0.20
    )

# Feature engineering
def prepare_input():

    weekday = (selected_date.weekday() + 1) % 7

    month = selected_date.month
    year = selected_date.year
    day = selected_date.day

    is_weekend = int(weekday in [0, 6])

    rush_hours = [7, 8, 9, 16, 17, 18, 19]
    is_rush_hour = int(hour in rush_hours)

    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    weekday_sin = np.sin(2 * np.pi * weekday / 7)
    weekday_cos = np.cos(2 * np.pi * weekday / 7)

    temp_difference = atemp - temp

    day_part = (
        "Night" if hour < 6
        else "Morning" if hour < 12
        else "Afternoon" if hour < 17
        else "Evening"
    )

    # Encoded features
    input_data = {
        "hr": hour,
        "holiday": int(holiday == "Yes"),
        "weekday": weekday,
        "workingday": int(workingday == "Yes"),
        "temp": temp,
        "atemp": atemp,
        "hum": humidity,
        "windspeed": windspeed,
        "year": year,
        "month": month,
        "day": day,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "weekday_sin": weekday_sin,
        "weekday_cos": weekday_cos,
        "temp_difference": temp_difference,

        "season_springer": int(season == "Spring"),
        "season_summer": int(season == "Summer"),
        "season_winter": int(season == "Winter"),

        "weathersit_Heavy Rain": int(weather == "Heavy Rain"),
        "weathersit_Light Snow": int(weather == "Light Snow"),
        "weathersit_Mist": int(weather == "Mist"),

        "day_part_Evening": int(day_part == "Evening"),
        "day_part_Morning": int(day_part == "Morning"),
        "day_part_Night": int(day_part == "Night")
    }

    input_df = pd.DataFrame([input_data])

    return input_df.reindex(columns=feature_columns)


# Prediction
if st.button("Predict Bike Rentals", type="primary"):

    input_df = prepare_input()

    prediction = model.predict(input_df)[0]
    prediction = max(0, prediction)

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Bike Rentals",
        value=f"{prediction:.0f}"
    )

    st.success(
        f"Estimated bike rentals: {prediction:.0f} per hour"
    )

    st.write("Prediction Input:")
    st.dataframe(input_df, use_container_width=True)


# Model comparison
st.divider()
st.header("Model Performance Comparison")

try:
    comparison = pd.read_csv("Bike_Rental_Model_Comparison.csv")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.subheader("Model Comparison Chart")

    st.bar_chart(comparison.set_index(comparison.columns[0]))

except Exception as e:
    st.warning(f"Could not load model comparison: {e}")


# Project conclusion
st.divider()

st.header("Project Overview")

st.write("""
This project predicts hourly bike rental demand using
Machine Learning Regression algorithms.

The project includes:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Model Training
- Model Evaluation
- Model Comparison
- Bike Rental Demand Prediction

The best-performing trained model is Gradient Boosting Regression.
""")

st.caption("Bike Rental Demand Prediction | Machine Learning Project")
