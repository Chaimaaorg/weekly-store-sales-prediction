"""
Contains helper functions for validating, filtering, and preparing DataFrames for display and analysis.
"""

import pandas as pd
import streamlit as st


def validate_dataframe(df: pd.DataFrame, required_columns: list) -> bool:
    """
    Validate that the DataFrame contains all required columns.
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        return False
    return True


def filter_dataframe(df, selected_stores=None, date_range=None):
    """
    Filter DataFrame by store and date range.
    """
    filtered = df.copy()

    if selected_stores:
        filtered = filtered[filtered['store'].isin(selected_stores)]

    if date_range and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered['date'] >= start) & (filtered['date'] <= end)]

    return filtered


def prepare_display_dataframe(df):
    """
    Prepare DataFrame for display in Streamlit with formatted columns.
    """
    display_df = df.copy()

    # Check if actual sales exist
    if 'weekly_sales' in display_df.columns:
        display_df['error'] = display_df['weekly_sales'] - display_df['predicted_sales']
        display_df['error_percentage'] = (display_df['error'] / display_df['weekly_sales'] * 100).round(2)

        # Formatting
        display_df['weekly_sales'] = display_df['weekly_sales'].apply(lambda x: f"${x:,.2f}")
        display_df['predicted_sales'] = display_df['predicted_sales'].apply(lambda x: f"${x:,.2f}")
        display_df['error'] = display_df['error'].apply(lambda x: f"${x:,.2f}")
        display_df['error_percentage'] = display_df['error_percentage'].apply(lambda x: f"{x:.2f}%")

        display_cols = ['store', 'date', 'weekly_sales', 'predicted_sales', 'error', 'error_percentage']
    else:
        display_df['predicted_sales'] = display_df['predicted_sales'].apply(lambda x: f"${x:,.2f}")
        display_cols = ['store', 'date', 'predicted_sales']

    # Add forecast type if exists
    if 'forecast_type' in df.columns:
        display_cols.append('forecast_type')

    return display_df[display_cols]


def get_holiday_counts(df):
    """
    Return counts of holiday occurrences in the DataFrame.
    """
    holiday_counts = {
        'Super Bowl': df['super_bowl_flag'].sum() if 'super_bowl_flag' in df.columns else 0,
        'Labour Day': df['labour_day_flag'].sum() if 'labour_day_flag' in df.columns else 0,
        'Thanksgiving': df['thanksgiving_flag'].sum() if 'thanksgiving_flag' in df.columns else 0,
        'Christmas': df['christmas_flag'].sum() if 'christmas_flag' in df.columns else 0
    }
    return pd.DataFrame.from_dict(holiday_counts, orient='index', columns=['Count'])
