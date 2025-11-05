"""
Weekly Sales Prediction System - Main Application
"""
import streamlit as st
import pandas as pd
import logging
import traceback

# Import configurations
from config.settings import PAGE_CONFIG, REQUIRED_COLUMNS,MODEL_PATHS

# Import utilities
from utils.feature_engineering import engineer_features
from utils.model_utils import load_model, make_predictions, forecast_future
from utils.metrics import calculate_metrics, get_error_statistics
from utils.data_processing import (
    validate_dataframe, prepare_display_dataframe,
    filter_dataframe, get_holiday_counts
)

# Import visualizations
from visualization.plots import (
    plot_sales_trends, plot_prediction_vs_actual,
    plot_error_distribution, plot_sales_by_holiday
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(**PAGE_CONFIG)

# Title and description
st.title("📊 Weekly Sales Prediction System")
st.markdown("Upload your sales data CSV file to get predictions based on historical patterns and features.")


def render_sidebar():
    """Render sidebar with mode selection and filters"""
    st.sidebar.header("🎯 Prediction Mode")
    
    prediction_mode = st.sidebar.radio(
        "Choose prediction type:",
        options=["Direct Prediction", "Future Forecast"],
        help="""
        **Direct Prediction**: Predict weekly_sales for the data in your uploaded CSV (requires baseline_model.pkl)
        
        **Future Forecast**: Use historical data to forecast future weeks (requires time_series_model.pkl)
        """
    )
    
    st.sidebar.markdown("---")
    
    # Additional settings for future forecast
    weeks_to_forecast = None
    if prediction_mode == "Future Forecast":
        weeks_to_forecast = st.sidebar.slider(
            "Weeks to Forecast",
            min_value=1,
            max_value=12,
            value=4,
            help="Number of weeks to predict into the future"
        )
    
    st.sidebar.header("🔍 Filters & Settings")
    
    return prediction_mode, weeks_to_forecast


def render_filters(df_result):
    """Render data filters in sidebar"""
    st.sidebar.subheader("Filter Data")
    
    # Store selection
    all_stores = sorted(df_result['store'].unique())
    selected_stores = st.sidebar.multiselect(
        "Select Stores",
        options=all_stores,
        default=all_stores[:min(3, len(all_stores))]
    )
    
    # Date range filter
    min_date = df_result['date'].min()
    max_date = df_result['date'].max()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    return selected_stores, date_range


def render_metrics_overview(df_filtered, selected_stores):
    """Render overview metrics"""
    st.header("📋 Data Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(df_filtered))
    with col2:
        st.metric("Selected Stores", len(selected_stores) if selected_stores else 0)
    with col3:
        if 'weekly_sales' in df_filtered.columns:
            actual_data = df_filtered[df_filtered.get('forecast_type', 'Historical') != 'Future']
            if len(actual_data) > 0:
                st.metric("Avg Actual Sales", f"${actual_data['weekly_sales'].mean():,.2f}")
            else:
                st.metric("Avg Actual Sales", "N/A")
        else:
            st.metric("Avg Actual Sales", "N/A")
    with col4:
        st.metric("Avg Predicted Sales", f"${df_filtered['predicted_sales'].mean():,.2f}")


def render_performance_metrics(historical_only):
    """Render performance metrics"""
    st.header("📈 Performance Metrics")
    
    rmse, mae, r2, mape = calculate_metrics(
        historical_only['weekly_sales'].values,
        historical_only['predicted_sales'].values
    )
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("RMSE", f"${rmse:,.2f}", 
                 help="Root Mean Squared Error - Lower is better")
    with col2:
        st.metric("MAE", f"${mae:,.2f}",
                 help="Mean Absolute Error - Lower is better")
    with col3:
        st.metric("R² Score", f"{r2:.4f}",
                 help="R-squared - Closer to 1 is better")
    with col4:
        st.metric("MAPE", f"{mape:.2f}%",
                 help="Mean Absolute Percentage Error - Lower is better")


def render_visualizations(df_filtered, selected_stores, has_actuals, prediction_mode):
    """Render all visualizations in tabs"""
    st.header("📊 Visualizations")
    
    tabs = ["Sales Trends", "Holiday Impact"]
    if has_actuals:
        tabs.insert(1, "Prediction vs Actual")
        tabs.insert(2, "Error Analysis")
    
    tab_objects = st.tabs(tabs)
    tab_idx = 0
    
    # Sales Trends
    with tab_objects[tab_idx]:
        if selected_stores:
            fig1 = plot_sales_trends(df_filtered, selected_stores, 
                                    include_forecast=prediction_mode=="Future Forecast")
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.warning("Please select at least one store from the sidebar")
    tab_idx += 1
    
    # Prediction vs Actual (only if we have actuals)
    if has_actuals:
        historical_only = df_filtered[df_filtered.get('forecast_type', 'Historical') != 'Future']
        
        with tab_objects[tab_idx]:
            if selected_stores:
                fig2 = plot_prediction_vs_actual(historical_only, selected_stores)
                if fig2:
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("Please select at least one store from the sidebar")
        tab_idx += 1
        
        # Error Analysis
        with tab_objects[tab_idx]:
            fig3 = plot_error_distribution(historical_only)
            if fig3:
                st.plotly_chart(fig3, use_container_width=True)
                
                # Error statistics
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Error Statistics")
                    stats = get_error_statistics(
                        historical_only['weekly_sales'].values,
                        historical_only['predicted_sales'].values
                    )
                    st.write(f"**Mean Error:** ${stats['mean_error']:,.2f}")
                    st.write(f"**Std Error:** ${stats['std_error']:,.2f}")
                    st.write(f"**Max Overestimation:** ${stats['max_overestimation']:,.2f}")
                    st.write(f"**Max Underestimation:** ${stats['max_underestimation']:,.2f}")
        tab_idx += 1
    
    # Holiday Impact
    with tab_objects[tab_idx]:
        fig4 = plot_sales_by_holiday(df_filtered)
        st.plotly_chart(fig4, use_container_width=True)


def render_feature_summary(df_filtered):
    """Render feature engineering summary"""
    st.header("⚙️ Feature Engineering Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Engineered Features")
        new_features = ['super_bowl_flag', 'labour_day_flag', 'thanksgiving_flag', 
                      'christmas_flag', 'week', 'month', 'year']
        for feature in new_features:
            st.write(f"✓ {feature}")
    
    with col2:
        st.subheader("Holiday Distribution")
        holiday_counts = get_holiday_counts(df_filtered)
        st.dataframe(holiday_counts)


def render_detailed_predictions(df_filtered, prediction_mode):
    """Render detailed predictions table"""
    st.header("📑 Detailed Predictions")
    
    display_df = prepare_display_dataframe(df_filtered)
    st.dataframe(display_df, use_container_width=True, height=400)
    
    # Download predictions
    csv = df_filtered.to_csv(index=False)
    st.download_button(
        label="📥 Download Full Results as CSV",
        data=csv,
        file_name=f"sales_predictions_{prediction_mode.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )


def render_example_format():
    """Render example CSV format"""
    st.info("👆 Please upload a CSV file to get started")
    
    with st.expander("ℹ️ Expected CSV Format"):
        st.write("Your CSV file should contain the following columns:")
        st.write("**Required columns:**")
        st.code(", ".join(REQUIRED_COLUMNS))
        
        st.write("**Optional column:**")
        st.code("weekly_sales (needed for performance evaluation)")
        
        st.write("\n**Example:**")
        example_data = pd.DataFrame({
            'store': [1, 1, 2],
            'date': ['05-02-2010', '12-02-2010', '05-02-2010'],
            'weekly_sales': [24924.50, 46039.49, 35034.06],
            'holiday_flag': [0, 1, 0],
            'temperature': [42.31, 38.51, 42.31],
            'fuel_Price': [2.572, 2.548, 2.572],
            'cpi': [211.096, 211.242, 211.096],
            'unemployment': [8.106, 8.106, 8.106]
        })
        st.dataframe(example_data)


def main():
    """Main application logic"""
    # Render sidebar
    prediction_mode, weeks_to_forecast = render_sidebar()
    
    # File uploader
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is None:
        render_example_format()
        return
    
    try:
        # Load and validate data
        df = pd.read_csv(uploaded_file)
        if not validate_dataframe(df,REQUIRED_COLUMNS):
            return
        
        # Engineer features
        df_engineered = engineer_features(df, prediction_mode)
        
        # Determine which model to use
        model_type = 'baseline' if prediction_mode == "Direct Prediction" else 'time_series'
        
        # Load model
        model = load_model(model_type=model_type,MODEL_PATHS=MODEL_PATHS)
        
        if model is None:
            return
        
        # Make predictions based on mode
        if prediction_mode == "Direct Prediction":
            predictions = make_predictions(model, df_engineered)
            if predictions is not None:
                df_engineered['predicted_sales'] = predictions
                df_engineered['forecast_type'] = 'Direct Prediction'
                df_result = df_engineered
        else:  # Future Forecast
            df_result = forecast_future(model, df_engineered, weeks_to_forecast)
        
        if df_result is None or 'predicted_sales' not in df_result.columns:
            logger.error("Prediction process failed")
            st.error("⚠️ Prediction process failed. Check logs for details.")
            return
        
        # Render filters
        selected_stores, date_range = render_filters(df_result)
        
        # Apply filters
        df_filtered = filter_dataframe(df_result, selected_stores, date_range)
        
        # Display prediction mode info
        if prediction_mode == "Future Forecast":
            st.info(f"📅 **Forecast Mode Active**: Showing {weeks_to_forecast} weeks of future predictions")
        else:
            st.info(f"📊 **Direct Prediction Mode**: Predicting sales for uploaded data")
        
        # Render metrics overview
        render_metrics_overview(df_filtered, selected_stores)
        
        # Performance Metrics (only for data with actual sales)
        has_actuals = 'weekly_sales' in df_filtered.columns
        historical_only = df_filtered[df_filtered.get('forecast_type', 'Historical') != 'Future'] \
            if 'forecast_type' in df_filtered.columns else df_filtered
        
        if has_actuals and len(historical_only) > 0:
            render_performance_metrics(historical_only)
        
        # Visualizations
        render_visualizations(df_filtered, selected_stores, has_actuals, prediction_mode)
        
        # Feature Engineering Summary
        render_feature_summary(df_filtered)
        
        # Detailed Predictions
        render_detailed_predictions(df_filtered, prediction_mode)
        
    except Exception as e:
        logger.error("=" * 50)
        logger.error("EXCEPTION CAUGHT IN MAIN BLOCK")
        logger.error("=" * 50)
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Error message: {str(e)}")
        logger.error("Full traceback:")
        logger.error(traceback.format_exc())
        
        st.error(f"❌ Error processing file: {str(e)}")
        st.error("**Error details:**")
        st.code(traceback.format_exc())
        st.info("Please ensure your CSV file has the required columns and is properly formatted.")


if __name__ == "__main__":
    main()