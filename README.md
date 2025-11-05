# 🏪 Weekly Store Sales Prediction App

This project is a **simple, interactive web application** that predicts **weekly store sales (demand)** based on historical data. It allows users to either forecast **future weeks’ sales** or generate **direct predictions** on uploaded datasets.

The goal of this app is to provide an intuitive interface for exploring data, understanding sales behavior, and visualizing model performance through metrics and dynamic plots.

---

## 🎯 Project Overview

Since the brief did not explicitly specify whether the task involved **future forecasting** or **direct regression**, I implemented **two approaches**:

1. **Direct Prediction** — Predict sales for the same dataset that is uploaded (using a regression model).
2. **Future Forecasting** — Predict sales for upcoming weeks based on historical trends and time-series features.

From the first exploration (EDA), weekly sales clearly show **time-dependent behavior**, where sales of a given week are influenced by previous weeks and time-related features (week number, month, year, holidays, etc.).

However, the brief also mentioned visual comparisons between **actual and predicted** values, which aligns more with a **regression setup** rather than pure time-series forecasting.

Therefore, I decided to implement both versions for flexibility and completeness.

---

## 🧠 Modeling Approach

The modeling pipeline consists of two main branches:

### 1. **Feature-Based Regression Model**

* Built using **traditional ML algorithms** (e.g., Linear Regression, Random Forest, XGBoost).
* Features engineered from:

  * Exploratory Data Analysis (EDA)
  * Temporal attributes (week, month, year)
  * Holiday indicators
  * Lag-based aggregations where applicable
* Used **cross-validation** and **hyperparameter tuning** to optimize performance.

### 2. **Time-Series Forecasting Model**

* Uses time-related and lag features extracted from the dataset.
* Predicts **future weeks** based on patterns learned from historical data.

Both models were trained and saved as:

```
models/
    baseline_model.pkl
    time_series_model.pkl
```

---

## 🖥️ Application Overview

The app is built using:

* **Python**
* **Streamlit** (for the interactive web UI)
* **Plotly** (for visualizations)
* **Pandas**, **NumPy**, **Scikit-learn**, and other utility libraries

### 🔧 Features

* Upload a custom CSV dataset.
* Choose between:

  * **Direct Prediction Mode**
  * **Future Forecast Mode**
* Explore:

  * Dataset overview and metrics
  * Model performance metrics (RMSE, MAE, R², MAPE)
  * Visualizations:

    * Weekly Sales Trends
    * Actual vs Predicted Sales
    * Error Distribution
    * Average Sales by Holiday Type
* Apply filters on:

  * Store selection
  * Date range
* Choose the **number of weeks** to forecast (for future prediction mode).
* Download the **predicted CSV output** directly.

---

## 🧩 Project Structure

```
assets/
config/
    settings.py
data/
    stores-sales.csv
models/
    baseline_model.pkl
    time_series_model.pkl
notebooks/
    01_model_training.ipynb
utils/
    data_processing.py
    feature_engineering.py
    metrics.py
    model_utils.py
visualization/
    plots.py
app.py
README.md
requirements.txt
```

**Folder Descriptions:**

* `utils/` → Data preparation, feature engineering, metrics, and model utilities
* `visualization/` → All Plotly charts and visualizations
* `models/` → Serialized trained models
* `data/` → Input datasets
* `notebooks/` → Jupyter notebooks for training and experimentation
* `config/` → Configuration settings
* `assets/` → (Optional) UI or static files (images, logos, etc.)

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Chaimaaorg/weekly-store-sales-prediction.git
cd weekly-store-sales-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run app.py
```

### 4. Upload Your Data

Your CSV file should contain at least the following columns:

```
store, date, holiday_flag, temperature, fuel_price, cpi, unemployment, weekly_sales (optional)
```

> 📝 The `weekly_sales` column is optional in **Direct Prediction Mode**,
> but required if you want to compare actual vs predicted performance.

---

## 📈 Example Output

* **Performance Metrics Table**
* **Sales Trend Line Chart (per store)**
* **Predicted vs Actual Comparison Plot**
* **Error Histogram**
* **Average Sales by Holiday Type**

📸 **App Screenshots**
Screenshots of the Streamlit interface are available in the [`assets/`](assets/) folder.  
They include examples of:
- The file upload interface  
- Prediction results table  
- Metrics and visualization sections  
---

## 🧰 Tech Stack

| Category      | Tools                           |
| ------------- | ------------------------------- |
| Frontend      | Streamlit, Plotly               |
| Backend       | Python                          |
| Data Science  | Pandas, NumPy, Scikit-learn     |
| Modeling      | Regression & Time-Series Models |
| Visualization | Plotly                          |
| Others        | Joblib, OS, ConfigParser        |

---
