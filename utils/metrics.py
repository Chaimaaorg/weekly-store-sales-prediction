"""
Contains utility functions to calculate and summarize model performance metrics.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(actual, predicted):
    """Calculate standard regression metrics."""
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return rmse, mae, r2, mape


def get_error_statistics(actual, predicted):
    """Return detailed error statistics."""
    error = actual - predicted
    stats = {
        "mean_error": np.mean(error),
        "std_error": np.std(error),
        "max_overestimation": np.min(error),
        "max_underestimation": np.max(error)
    }
    return stats
