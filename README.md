# 🚲 Bike Rental Demand Prediction Using Machine Learning

## 📌 Project Overview

The **Bike Rental Demand Prediction** project aims to predict the number of bikes rented per hour using Machine Learning Regression algorithms.

The system analyzes factors such as date, time, season, temperature, humidity, windspeed, and weather conditions to estimate hourly bike rental demand.

The project includes data preprocessing, exploratory data analysis, feature engineering, model training, model evaluation, and deployment using Streamlit.

## 🎯 Objectives

- Predict hourly bike rental demand using machine learning.
- Identify factors influencing bike rental patterns.
- Analyze the impact of weather, seasons, and time on rental demand.
- Compare different regression algorithms.
- Select the best-performing model based on evaluation metrics.
- Develop an interactive web application for making predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
Bike-Rental-Prediction/
│
├── Dataset/
│   └── bike_rental_dataset.csv
│
├── Bike_Rental_Individual_Models.ipynb
│
├── app.py
│
├── Bike_Rental_Best_Model.joblib
│
├── Bike_Rental_Model_Comparison.csv
│
├── requirements.txt
│
└── README.md
```

## 📊 Dataset Description

The dataset contains historical bike rental information, including:

- Date and time
- Season
- Weather conditions
- Temperature
- Feels-like temperature
- Humidity
- Windspeed
- Holiday information
- Working day information
- Hourly bike rental count

**Target Variable:** Hourly Bike Rentals (`cnt`)

## ⚙️ Project Workflow

### 1. Data Preprocessing
- Loaded the dataset using Pandas.
- Checked missing values and duplicate records.
- Performed data cleaning.
- Converted date and time-related variables into suitable formats.

### 2. Exploratory Data Analysis (EDA)
- Analyzed hourly, daily, monthly, and seasonal rental patterns.
- Studied the relationship between weather conditions and bike rentals.
- Used visualizations to identify demand trends and patterns.

### 3. Feature Engineering

Created additional features to improve model performance:

- Year, month, day, and weekday extraction.
- Weekend identification.
- Rush-hour identification.
- Cyclical encoding of hour, month, and weekday.
- Temperature difference.
- Seasonal and weather condition encoding.
- Time-of-day categorization.

### 4. Machine Learning Models

Implemented and evaluated the following regression algorithms:

- Decision Tree Regression
- Random Forest Regression
- Gradient Boosting Regression

### 5. Model Evaluation

Evaluated the models using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## 📈 Model Performance Comparison

| Algorithm | RMSE | R² Score |
|---|---:|---:|
| Gradient Boosting | **72.0457** | **0.8932** |
| Random Forest | 76.2042 | 0.8806 |
| Decision Tree | 84.6856 | 0.8525 |

### 🏆 Best Performing Model: Gradient Boosting Regression

Gradient Boosting achieved the best performance among the evaluated models.

- **RMSE:** 72.0457
- **R² Score:** 0.8932

The R² score indicates that the model explains approximately 89.32% of the variation in hourly bike rental counts on the test dataset.

## 🌐 Streamlit Web Application

The trained Gradient Boosting model was integrated into an interactive Streamlit application.

### Application Features

- Date and time selection.
- Season selection.
- Weather condition selection.
- Temperature, humidity, and windspeed inputs.
- Hourly bike rental demand prediction.
- Model performance comparison.
- Interactive model comparison visualization.

### Run the Application Locally

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Navigate to the project folder**

```bash
cd Bike-Rental-Prediction
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run Streamlit**

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📦 Requirements

The main dependencies include:

- streamlit
- pandas
- numpy
- matplotlib
- joblib
- scikit-learn

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## 💡 Project Outcomes

- Successfully developed a machine learning model to predict hourly bike rental demand.
- Identified important temporal and weather-related patterns affecting rentals.
- Compared three regression algorithms and selected Gradient Boosting as the best-performing model.
- Achieved an R² score of 89.32%.
- Developed an interactive Streamlit application for real-time user-input-based predictions.

## 🔮 Future Enhancements

- Integrate real-time weather API data.
- Add interactive demand trend dashboards.
- Deploy the application publicly.
- Explore advanced ensemble and time-series forecasting techniques.
- Extend predictions to daily and monthly bike rental demand.

## 👩‍💻 Author

**Sinchan Birsal**

Machine Learning | Python | Data Analytics

---

⭐ If you find this project useful, consider giving the repository a star!
