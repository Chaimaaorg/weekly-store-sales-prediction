"""
Contains all Plotly visualization functions for the sales prediction app.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def plot_sales_trends(df, selected_stores, include_forecast=False):
    """Plot weekly sales trends for selected stores."""
    df_filtered = df[df['store'].isin(selected_stores)]
    fig = go.Figure()

    for store in selected_stores:
        store_data = df_filtered[df_filtered['store'] == store]

        if 'forecast_type' in store_data.columns:
            historical = store_data[store_data['forecast_type'] != 'Future']
            future = store_data[store_data['forecast_type'] == 'Future']

            if 'weekly_sales' in historical.columns and len(historical) > 0:
                fig.add_trace(go.Scatter(
                    x=historical['date'], y=historical['weekly_sales'],
                    name=f"Store {store} - Historical", mode='lines', line=dict(width=2)
                ))

            if len(future) > 0:
                fig.add_trace(go.Scatter(
                    x=future['date'], y=future['predicted_sales'],
                    name=f"Store {store} - Forecast", mode='lines',
                    line=dict(width=2, dash='dash')
                ))
        else:
            fig.add_trace(go.Scatter(
                x=store_data['date'], y=store_data['weekly_sales'],
                name=f"Store {store}", mode='lines', line=dict(width=2)
            ))

    fig.update_layout(
        title='Weekly Sales Trends by Store',
        xaxis_title='Date',
        yaxis_title='Weekly Sales ($)',
        height=400,
        hovermode='x unified'
    )
    return fig


def plot_prediction_vs_actual(df, selected_stores):
    """Plot actual vs predicted sales."""
    df_filtered = df[df['store'].isin(selected_stores)]
    if 'weekly_sales' not in df_filtered.columns:
        return None

    fig = go.Figure()
    for store in selected_stores:
        store_data = df_filtered[df_filtered['store'] == store]
        fig.add_trace(go.Scatter(
            x=store_data['date'], y=store_data['weekly_sales'],
            name=f"Store {store} - Actual", mode='lines', line=dict(width=2)
        ))
        fig.add_trace(go.Scatter(
            x=store_data['date'], y=store_data['predicted_sales'],
            name=f"Store {store} - Predicted", mode='lines', line=dict(width=2, dash='dash')
        ))

    fig.update_layout(
        title='Predicted vs Actual Sales',
        xaxis_title='Date',
        yaxis_title='Weekly Sales ($)',
        height=400,
        hovermode='x unified'
    )
    return fig


def plot_error_distribution(df):
    """Plot histogram of prediction errors."""
    if 'weekly_sales' not in df.columns:
        return None
    df['error'] = df['weekly_sales'] - df['predicted_sales']
    fig = go.Figure([go.Histogram(x=df['error'], nbinsx=50)])
    fig.update_layout(
        title='Prediction Error Distribution',
        xaxis_title='Error (Actual - Predicted)',
        yaxis_title='Frequency',
        height=400
    )
    return fig


def plot_sales_by_holiday(df):
    """Plot average sales by holiday type."""
    sales_col = 'weekly_sales' if 'weekly_sales' in df.columns else 'predicted_sales'
    holiday_sales = []

    for holiday in ['super_bowl', 'labour_day', 'thanksgiving', 'christmas']:
        flag_col = f'{holiday}_flag'
        if flag_col in df.columns:
            avg_sales = df[df[flag_col] == 1][sales_col].mean()
            holiday_sales.append({'Holiday': holiday.replace('_', ' ').title(), 'Avg Sales': avg_sales})

    non_holiday_sales = df[df['holiday_flag'] == 0][sales_col].mean() if 'holiday_flag' in df.columns else None
    holiday_sales.append({'Holiday': 'Non-Holiday', 'Avg Sales': non_holiday_sales})

    df_holiday = pd.DataFrame(holiday_sales)
    fig = px.bar(df_holiday, x='Holiday', y='Avg Sales',
                 title=f'Average Sales by Holiday Type ({ "Actual" if sales_col == "weekly_sales" else "Predicted" })',
                 labels={'Avg Sales': 'Average Weekly Sales ($)'})
    fig.update_layout(height=400)
    return fig
