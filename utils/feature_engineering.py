"""
Contains helper function for feature engineering creation.
"""

import pandas as pd
import numpy as np

def engineer_features(df, forecast_type='Direct Prediction'):
    """
    Engineer features for weekly sales prediction.
    
    Parameters:
        df: pd.DataFrame
            Input DataFrame with columns:
            ['store', 'date', 'weekly_sales', 'holiday_flag', 'temperature',
             'fuel_Price', 'cpi', 'unemployment']
        forecast_type: str
            Either 'Direct' for direct prediction (no TS features) or
            'TimeSeries' for future forecasting (adds cyclical + lag features)
    
    Returns:
        df_engineered: pd.DataFrame with engineered features
    """
    df_engineered = df.copy()
    
    # Convert date
    df_engineered['date'] = pd.to_datetime(df_engineered['date'], format='%d-%m-%Y')
    
    # Basic features
    df_engineered['week'] = df_engineered['date'].dt.isocalendar().week.astype(int)
    df_engineered['month'] = df_engineered['date'].dt.month
    df_engineered['year'] = df_engineered['date'].dt.year
    
    # Define holidays
    holidays = {
        'super_bowl': [(2, 12), (2, 11), (2, 10), (2, 8)],
        'labour_day': [(9, 10), (9, 9), (9, 7), (9, 6)],
        'thanksgiving': [(11, 26), (11, 25), (11, 23), (11, 29)],
        'christmas': [(12, 31), (12, 30), (12, 28), (12, 27)]
    }
    
    # Holiday flags
    df_engineered['month_day'] = list(zip(df_engineered['date'].dt.month, df_engineered['date'].dt.day))
    for holiday, dates in holidays.items():
        df_engineered[f'{holiday}_flag'] = df_engineered['month_day'].isin(dates).astype(int)
    df_engineered['holiday_flag'] = df_engineered[['super_bowl_flag','labour_day_flag','thanksgiving_flag','christmas_flag']].max(axis=1)
    df_engineered = df_engineered.drop(columns=['month_day'])
    
    # Add cyclical and lag features only for time series forecasting
    if forecast_type == 'Future Forecast':
        # Cyclical features
        df_engineered['week_sin'] = np.sin(2 * np.pi * (df_engineered['week'] - 1) / 52)
        df_engineered['week_cos'] = np.cos(2 * np.pi * (df_engineered['week'] - 1) / 52)
        df_engineered['month_sin'] = np.sin(2 * np.pi * (df_engineered['month'] - 1) / 12)
        df_engineered['month_cos'] = np.cos(2 * np.pi * (df_engineered['month'] - 1) / 12)

        # Sort by store and date
        df_engineered = df_engineered.sort_values(by=['store', 'date']).reset_index(drop=True)

        # Lag features
        df_engineered['lag_1_sales'] = df_engineered.groupby('store')['weekly_sales'].shift(1)
        df_engineered['lag_52_sales'] = df_engineered.groupby('store')['weekly_sales'].shift(52)
        df_engineered['rolling_mean_4'] = df_engineered.groupby('store')['weekly_sales'].shift(1).rolling(window=4).mean()
        
        # Drop NaNs created by lag/rolling
        df_engineered = df_engineered.dropna(subset=['lag_1_sales', 'lag_52_sales', 'rolling_mean_4'])

    # Add forecast_type column
    df_engineered['forecast_type'] = forecast_type
    
    return df_engineered
