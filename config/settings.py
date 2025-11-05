"""
Configuration settings for the sales prediction application
"""

# Page configuration
PAGE_CONFIG = {
    'page_title': "Weekly Sales Predictor",
    'page_icon': "📊",
    'layout': "wide"
}

# Holiday definitions
HOLIDAYS = {
    'super_bowl': [(2, 12), (2, 11), (2, 10), (2, 8)],
    'labour_day': [(9, 10), (9, 9), (9, 7), (9, 6)],
    'thanksgiving': [(11, 26), (11, 25), (11, 23), (11, 29)],
    'christmas': [(12, 31), (12, 30), (12, 28), (12, 27)]
}

# Feature columns for predictions
BASELINE_FEATURES = [
    'store', 'holiday_flag', 'temperature', 'fuel_Price',
    'cpi', 'unemployment', 'super_bowl_flag', 'labour_day_flag',
    'thanksgiving_flag', 'christmas_flag', 'week', 'month', 'year'
]

TIME_SERIES_FEATURES = BASELINE_FEATURES + [
    'week_sin', 'week_cos', 'month_sin', 'month_cos',
    'lag_1_sales', 'lag_52_sales', 'rolling_mean_4'
]

# Required columns in uploaded CSV
REQUIRED_COLUMNS = [
    'store', 'date', 'holiday_flag', 'temperature',
    'fuel_Price', 'cpi', 'unemployment'
]

# Model paths
MODEL_PATHS = {
    'baseline': 'models/baseline_model.pkl',
    'time_series': 'models/time_series_model.pkl'
}

# Prediction modes
PREDICTION_MODES = {
    'direct': 'Direct Prediction',
    'forecast': 'Future Forecast'
}