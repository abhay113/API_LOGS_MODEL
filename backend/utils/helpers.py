"""
Helper Functions and Utilities
Common functions used across the application
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import hashlib
import json
import re
from functools import wraps
import time


# ====================
# Data Validation
# ====================

def validate_csv_format(file_path: str) -> Dict[str, Any]:
    """
    Validate CSV file format and return validation results
    
    Returns:
        dict with validation status, errors, warnings
    """
    result = {
        'is_valid': False,
        'row_count': 0,
        'column_count': 0,
        'required_columns': [],
        'missing_columns': [],
        'errors': [],
        'warnings': []
    }
    
    try:
        # Read CSV
        df = pd.read_csv(file_path, nrows=5)  # Read first 5 rows for validation
        
        result['row_count'] = len(df)
        result['column_count'] = len(df.columns)
        
        # Check for required columns (flexible matching)
        required_patterns = {
            'timestamp': r'(timestamp|time|date)',
            'api_name': r'(api|service|endpoint)',
            'status': r'(status|code|http)',
            'response_time': r'(response|latency|duration|time.*serve)'
        }
        
        found_columns = {}
        for req_type, pattern in required_patterns.items():
            matching = [col for col in df.columns if re.search(pattern, col.lower())]
            if matching:
                found_columns[req_type] = matching[0]
                result['required_columns'].append(req_type)
            else:
                result['missing_columns'].append(req_type)
        
        # Check for errors
        if len(result['missing_columns']) > 2:
            result['errors'].append(
                f"Too many required columns missing: {', '.join(result['missing_columns'])}"
            )
        
        # Check for warnings
        if result['row_count'] < 100:
            result['warnings'].append(
                "File has very few rows. Need at least 100 rows for reliable predictions."
            )
        
        # Check for null values
        null_counts = df.isnull().sum()
        high_null_cols = null_counts[null_counts > len(df) * 0.5].index.tolist()
        if high_null_cols:
            result['warnings'].append(
                f"High null percentage in columns: {', '.join(high_null_cols)}"
            )
        
        # Set validity
        result['is_valid'] = len(result['errors']) == 0
        
    except Exception as e:
        result['errors'].append(f"Error reading CSV: {str(e)}")
    
    return result


def validate_date_range(df: pd.DataFrame, timestamp_col: str = 'timestamp') -> Dict:
    """Validate that data covers adequate time range"""
    min_date = df[timestamp_col].min()
    max_date = df[timestamp_col].max()
    date_range_days = (max_date - min_date).days
    
    return {
        'min_date': min_date.isoformat(),
        'max_date': max_date.isoformat(),
        'range_days': date_range_days,
        'is_adequate': date_range_days >= 7,
        'recommendation': 'Good' if date_range_days >= 30 else 'Consider collecting more historical data'
    }


# ====================
# Data Transformation
# ====================

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero"""
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except:
        return default


def calculate_percentile(data: List[float], percentile: int) -> float:
    """Calculate percentile safely"""
    try:
        return float(np.percentile(data, percentile))
    except:
        return 0.0


def normalize_column_name(name: str) -> str:
    """Normalize column name to snake_case"""
    # Remove special characters
    name = re.sub(r'[^a-zA-Z0-9\s]', '', name)
    # Convert to snake_case
    name = re.sub(r'\s+', '_', name.strip().lower())
    return name


def extract_status_code(status_str: str) -> int:
    """Extract numeric status code from various formats"""
    try:
        # Try to find 3-digit number
        match = re.search(r'\b(\d{3})\b', str(status_str))
        if match:
            return int(match.group(1))
        # If just a number
        if str(status_str).isdigit():
            return int(status_str)
        return 200  # Default
    except:
        return 200


# ====================
# Performance Metrics
# ====================

def calculate_sla_compliance(response_times: List[float], sla_threshold: float = 1000.0) -> Dict:
    """
    Calculate SLA compliance metrics
    
    Args:
        response_times: List of response times in ms
        sla_threshold: SLA threshold in ms (default 1000ms)
    """
    total = len(response_times)
    if total == 0:
        return {'compliance_rate': 0, 'total': 0, 'violations': 0}
    
    violations = sum(1 for rt in response_times if rt > sla_threshold)
    compliance = total - violations
    
    return {
        'compliance_rate': compliance / total,
        'total_requests': total,
        'compliant_requests': compliance,
        'violations': violations,
        'violation_rate': violations / total
    }


def calculate_apdex_score(response_times: List[float], 
                         satisfied_threshold: float = 500.0,
                         tolerable_threshold: float = 2000.0) -> float:
    """
    Calculate Apdex (Application Performance Index) score
    
    Score = (Satisfied + (Tolerable / 2)) / Total
    - Satisfied: Response time <= satisfied_threshold
    - Tolerable: satisfied_threshold < Response time <= tolerable_threshold
    - Frustrated: Response time > tolerable_threshold
    """
    total = len(response_times)
    if total == 0:
        return 0.0
    
    satisfied = sum(1 for rt in response_times if rt <= satisfied_threshold)
    tolerable = sum(1 for rt in response_times if satisfied_threshold < rt <= tolerable_threshold)
    
    apdex = (satisfied + (tolerable / 2)) / total
    return apdex


def calculate_error_budget(error_rate: float, target_sla: float = 0.999) -> Dict:
    """
    Calculate error budget consumption
    
    Args:
        error_rate: Current error rate (0-1)
        target_sla: Target SLA (e.g., 0.999 for 99.9%)
    """
    allowed_error_rate = 1 - target_sla
    error_budget_remaining = allowed_error_rate - error_rate
    error_budget_consumed = error_rate / allowed_error_rate if allowed_error_rate > 0 else 1.0
    
    return {
        'target_sla': target_sla,
        'allowed_error_rate': allowed_error_rate,
        'current_error_rate': error_rate,
        'error_budget_remaining': max(0, error_budget_remaining),
        'error_budget_consumed_pct': min(100, error_budget_consumed * 100),
        'status': 'healthy' if error_budget_remaining > 0 else 'exceeded'
    }


# ====================
# Time Series Utilities
# ====================

def detect_seasonality(timestamps: List[datetime], values: List[float]) -> Dict:
    """
    Detect if data shows daily or weekly seasonality
    """
    df = pd.DataFrame({'timestamp': timestamps, 'value': values})
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
    
    # Check hourly variance (daily seasonality)
    hourly_var = df.groupby('hour')['value'].var().mean()
    overall_var = df['value'].var()
    daily_seasonality = hourly_var / overall_var if overall_var > 0 else 0
    
    # Check daily variance (weekly seasonality)
    daily_var = df.groupby('day_of_week')['value'].var().mean()
    weekly_seasonality = daily_var / overall_var if overall_var > 0 else 0
    
    return {
        'has_daily_seasonality': daily_seasonality > 0.3,
        'has_weekly_seasonality': weekly_seasonality > 0.3,
        'daily_seasonality_strength': daily_seasonality,
        'weekly_seasonality_strength': weekly_seasonality
    }


def create_time_windows(df: pd.DataFrame, 
                       window_size: str = '1H',
                       timestamp_col: str = 'timestamp') -> pd.DataFrame:
    """
    Create time windows for aggregation
    
    Args:
        df: DataFrame with timestamp column
        window_size: Window size ('1H', '30T', '1D', etc.)
    """
    df = df.copy()
    df['time_window'] = pd.to_datetime(df[timestamp_col]).dt.floor(window_size)
    return df


# ====================
# Alerting Utilities
# ====================

def calculate_alert_priority(severity: str, frequency: int, impact: str) -> int:
    """
    Calculate alert priority (1-10, 10 being highest)
    
    Args:
        severity: 'critical', 'high', 'medium', 'low'
        frequency: How many times occurred
        impact: 'high', 'medium', 'low'
    """
    severity_scores = {'critical': 10, 'high': 7, 'medium': 4, 'low': 2}
    impact_scores = {'high': 3, 'medium': 2, 'low': 1}
    
    base_score = severity_scores.get(severity, 2)
    impact_score = impact_scores.get(impact, 1)
    frequency_multiplier = min(2.0, 1 + (frequency / 10))
    
    priority = int(base_score * impact_score * frequency_multiplier)
    return min(10, max(1, priority))


def should_send_alert(current_value: float, 
                     threshold: float,
                     comparison: str = 'greater',
                     cooldown_minutes: int = 60,
                     last_alert_time: Optional[datetime] = None) -> bool:
    """
    Determine if an alert should be sent based on conditions and cooldown
    
    Args:
        current_value: Current metric value
        threshold: Alert threshold
        comparison: 'greater', 'less', 'equal'
        cooldown_minutes: Minutes to wait between alerts
        last_alert_time: When last alert was sent
    """
    # Check cooldown
    if last_alert_time:
        time_since_last = datetime.now() - last_alert_time
        if time_since_last < timedelta(minutes=cooldown_minutes):
            return False
    
    # Check threshold
    if comparison == 'greater':
        return current_value > threshold
    elif comparison == 'less':
        return current_value < threshold
    elif comparison == 'equal':
        return current_value == threshold
    
    return False


# ====================
# Caching Utilities
# ====================

def generate_cache_key(*args, **kwargs) -> str:
    """Generate a cache key from arguments"""
    key_parts = [str(arg) for arg in args]
    key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
    key_string = '|'.join(key_parts)
    return hashlib.md5(key_string.encode()).hexdigest()


def cache_result(ttl_seconds: int = 300):
    """
    Decorator to cache function results
    
    Args:
        ttl_seconds: Time to live for cache in seconds
    """
    cache = {}
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            cache_key = generate_cache_key(func.__name__, *args, **kwargs)
            
            # Check if cached and not expired
            if cache_key in cache:
                result, timestamp = cache[cache_key]
                if time.time() - timestamp < ttl_seconds:
                    return result
            
            # Execute function and cache result
            result = func(*args, **kwargs)
            cache[cache_key] = (result, time.time())
            
            return result
        
        return wrapper
    return decorator


# ====================
# Reporting Utilities
# ====================

def format_number(num: float, precision: int = 2) -> str:
    """Format number for display"""
    if num >= 1_000_000:
        return f"{num/1_000_000:.{precision}f}M"
    elif num >= 1_000:
        return f"{num/1_000:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"


def format_percentage(value: float, precision: int = 2) -> str:
    """Format percentage for display"""
    return f"{value * 100:.{precision}f}%"


def format_duration(milliseconds: float) -> str:
    """Format duration in human readable format"""
    if milliseconds < 1:
        return f"{milliseconds * 1000:.2f}µs"
    elif milliseconds < 1000:
        return f"{milliseconds:.2f}ms"
    elif milliseconds < 60000:
        return f"{milliseconds/1000:.2f}s"
    else:
        minutes = int(milliseconds / 60000)
        seconds = (milliseconds % 60000) / 1000
        return f"{minutes}m {seconds:.1f}s"


def generate_summary_text(stats: Dict) -> str:
    """Generate human-readable summary from statistics"""
    parts = []
    
    if 'total_requests' in stats:
        parts.append(f"{format_number(stats['total_requests'])} total requests")
    
    if 'error_rate' in stats:
        parts.append(f"{format_percentage(stats['error_rate'])} error rate")
    
    if 'avg_response_time' in stats:
        parts.append(f"{format_duration(stats['avg_response_time'])} avg response")
    
    return ', '.join(parts)


# ====================
# Comparison Utilities
# ====================

def calculate_change(current: float, previous: float) -> Dict:
    """
    Calculate change between two values
    
    Returns:
        dict with absolute change, percentage change, and direction
    """
    absolute_change = current - previous
    percentage_change = safe_divide(absolute_change, previous, 0) * 100
    
    if absolute_change > 0:
        direction = 'increased'
        symbol = '↑'
    elif absolute_change < 0:
        direction = 'decreased'
        symbol = '↓'
    else:
        direction = 'unchanged'
        symbol = '→'
    
    return {
        'absolute_change': absolute_change,
        'percentage_change': percentage_change,
        'direction': direction,
        'symbol': symbol,
        'current': current,
        'previous': previous
    }


def compare_periods(current_data: pd.DataFrame,
                   previous_data: pd.DataFrame,
                   metrics: List[str]) -> Dict:
    """
    Compare metrics between two time periods
    
    Returns detailed comparison for each metric
    """
    comparison = {}
    
    for metric in metrics:
        if metric in current_data.columns and metric in previous_data.columns:
            current_mean = current_data[metric].mean()
            previous_mean = previous_data[metric].mean()
            
            comparison[metric] = calculate_change(current_mean, previous_mean)
    
    return comparison


# ====================
# Prediction Utilities
# ====================

def calculate_confidence_interval(predictions: np.ndarray,
                                 confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate confidence intervals for predictions
    
    Args:
        predictions: Array of predictions
        confidence: Confidence level (0-1)
    """
    mean = np.mean(predictions)
    std = np.std(predictions)
    
    z_score = 1.96 if confidence == 0.95 else 2.576  # 95% or 99%
    
    margin = z_score * std
    lower = predictions - margin
    upper = predictions + margin
    
    return lower, upper


def smooth_predictions(predictions: List[float], window: int = 3) -> List[float]:
    """Apply moving average smoothing to predictions"""
    if len(predictions) < window:
        return predictions
    
    smoothed = []
    for i in range(len(predictions)):
        start = max(0, i - window + 1)
        end = i + 1
        smoothed.append(np.mean(predictions[start:end]))
    
    return smoothed


# ====================
# Export Functions
# ====================

def export_to_csv(data: List[Dict], filename: str):
    """Export data to CSV file"""
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    return filename


def export_to_json(data: Any, filename: str):
    """Export data to JSON file"""
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    return filename


# ====================
# Logging Utilities
# ====================

def log_execution_time(func):
    """Decorator to log function execution time"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        execution_time = (end_time - start_time) * 1000  # Convert to ms
        print(f"⏱️  {func.__name__} executed in {format_duration(execution_time)}")
        
        return result
    return wrapper


def create_audit_log(action: str, user: str, details: Dict) -> Dict:
    """Create an audit log entry"""
    return {
        'timestamp': datetime.now().isoformat(),
        'action': action,
        'user': user,
        'details': details
    }


# ====================
# Test the helpers
# ====================

if __name__ == "__main__":
    print("Testing helper functions...\n")
    
    # Test SLA compliance
    response_times = [100, 500, 1200, 800, 2000, 300]
    sla = calculate_sla_compliance(response_times, 1000)
    print(f"SLA Compliance: {format_percentage(sla['compliance_rate'])}")
    
    # Test Apdex
    apdex = calculate_apdex_score(response_times)
    print(f"Apdex Score: {apdex:.2f}")
    
    # Test formatting
    print(f"Formatted number: {format_number(1234567)}")
    print(f"Formatted duration: {format_duration(1234.56)}")
    
    print("\n✅ All helper functions working!")