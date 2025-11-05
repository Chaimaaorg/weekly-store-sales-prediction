"""
Contains helper functions for model loading, model prediction for direct predictions or future forecasting.
"""

import pandas as pd
import numpy as np
import pickle
import streamlit as st
import traceback
import logging as logger
from datetime import timedelta

def load_model(model_type='baseline',MODEL_PATHS=None):
    """Load the pre-trained model"""
    try:
        model_file = MODEL_PATHS.get(model_type, f'models/{model_type}_model.pkl')
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error(f"Model file '{model_type}_model.pkl' not found. Please ensure the model file is in the models directory.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def make_predictions(model, df):
    """Make predictions using the loaded model"""
    try:
        logger.info(f"Starting predictions. DataFrame shape: {df.shape}")
        
        feature_columns = ['store', 'holiday_flag', 'temperature', 'fuel_Price', 
                          'cpi', 'unemployment', 'super_bowl_flag', 'labour_day_flag',
                          'thanksgiving_flag', 'christmas_flag', 'week', 'month', 'year']
        
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            st.error(f"Missing required columns: {missing_cols}")
            return None
        
        X = df[feature_columns]
        logger.info(f"Feature matrix shape: {X.shape}")
        logger.info(f"Feature matrix sample:\n{X.head()}")
        
        predictions = model.predict(X)
        logger.info(f"Predictions generated. Shape: {predictions.shape}, Sample: {predictions[:5]}")
        
        return predictions
    except Exception as e:
        logger.error(f"Error in make_predictions: {str(e)}")
        logger.error(traceback.format_exc())
        st.error(f"Error making predictions: {str(e)}")
        return None


def forecast_future(model, df, weeks_ahead=4):
    """
    Forecast future sales based on already engineered features.
    df must contain lag features, cyclical features, holiday flags, etc.
    """
    try:
        df_sorted = df.sort_values(['store', 'date']).copy()
        forecast_results = []
        for store in df_sorted['store'].unique():
            store_data = df_sorted[df_sorted['store'] == store].copy()
            # Historical predictions
            feature_cols = [
                'store', 'holiday_flag', 'temperature', 'fuel_Price',
                'cpi', 'unemployment', 'super_bowl_flag', 'labour_day_flag',
                'thanksgiving_flag', 'christmas_flag', 'week', 'month', 'year',
                'week_sin', 'week_cos', 'month_sin', 'month_cos',
                'lag_1_sales', 'lag_52_sales', 'rolling_mean_4'
            ]
            X_hist = store_data[feature_cols]
            store_data['predicted_sales'] = model.predict(X_hist)
            store_data['forecast_type'] = 'Historical'
            forecast_results.append(store_data)
            # Future predictions
            last_rows = store_data.tail(52).copy()
            last_row = store_data.iloc[-1]
            for week in range(1, weeks_ahead + 1):
                future_row = last_row.copy()
                future_row['date'] = last_row['date'] + timedelta(weeks=week)
                future_row['week'] = future_row['date'].isocalendar().week
                future_row['month'] = future_row['date'].month
                future_row['year'] = future_row['date'].year
                # Lag features from previous predictions
                future_row['lag_1_sales'] = last_rows['predicted_sales'].iloc[-1]
                future_row['lag_52_sales'] = last_rows['predicted_sales'].iloc[-52] if len(last_rows) >= 52 else np.nan
                future_row['rolling_mean_4'] = last_rows['predicted_sales'].tail(4).mean() if len(last_rows) >= 4 else np.nan
                # Ensure forecast_type
                future_row['forecast_type'] = 'Future'
                # Predict - FIX: Use DataFrame constructor with feature_cols
                X_future = pd.DataFrame([future_row[feature_cols]], columns=feature_cols)
                future_row['predicted_sales'] = model.predict(X_future)[0]
                forecast_results.append(future_row.to_frame().T)
                last_rows = pd.concat([last_rows, pd.DataFrame([future_row])], ignore_index=True)
        return pd.concat(forecast_results, ignore_index=True)
    except Exception as e:
        st.error(f"Error forecasting future: {str(e)}")
        return None
    