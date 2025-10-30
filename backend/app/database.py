"""
Database Manager
Handles all database operations including storing predictions, logs, and metadata
"""

import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import contextmanager
import os


class DatabaseManager:
    """
    Manages SQLite database for storing:
    - Prediction history
    - Query logs
    - Anomaly detections
    - System metrics
    - Model metadata
    """
    
    def __init__(self, db_path: str = "backend/data/api_analytics.db"):
        """Initialize database manager"""
        self.db_path = db_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Initialize database
        self._initialize_database()
        
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dictionaries
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _initialize_database(self):
        """Create all necessary tables"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # System initialization metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS initialization_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    data_file TEXT,
                    total_rows INTEGER,
                    models_trained TEXT,
                    features_count INTEGER,
                    status TEXT DEFAULT 'success'
                )
            """)
            
            # File upload metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS upload_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER,
                    upload_time TEXT NOT NULL,
                    file_path TEXT,
                    processed BOOLEAN DEFAULT 0
                )
            """)
            
            # Predictions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    prediction_type TEXT NOT NULL,
                    api_name TEXT,
                    result TEXT,
                    confidence REAL,
                    risk_level TEXT,
                    INDEX idx_timestamp (timestamp),
                    INDEX idx_api_name (api_name),
                    INDEX idx_type (prediction_type)
                )
            """)
            
            # Forecasts table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    generated_at TEXT NOT NULL,
                    forecast_timestamp TEXT NOT NULL,
                    predicted_calls INTEGER,
                    lower_bound INTEGER,
                    upper_bound INTEGER,
                    actual_calls INTEGER,
                    INDEX idx_forecast_time (forecast_timestamp)
                )
            """)
            
            # Anomalies table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS anomalies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    api_name TEXT NOT NULL,
                    response_time REAL,
                    status_code TEXT,
                    anomaly_score REAL,
                    description TEXT,
                    severity TEXT,
                    acknowledged BOOLEAN DEFAULT 0,
                    INDEX idx_detected (detected_at),
                    INDEX idx_severity (severity)
                )
            """)
            
            # Query logs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    query_type TEXT,
                    result_count INTEGER,
                    response_time_ms REAL,
                    INDEX idx_query_time (timestamp)
                )
            """)
            
            # Health reports table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS health_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    generated_at TEXT NOT NULL,
                    report_data TEXT NOT NULL,
                    summary_stats TEXT,
                    recommendations TEXT,
                    INDEX idx_generated (generated_at)
                )
            """)
            
            # System metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL,
                    unit TEXT,
                    INDEX idx_metric_time (timestamp, metric_name)
                )
            """)
            
            # Model performance table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    accuracy REAL,
                    precision_score REAL,
                    recall REAL,
                    f1_score REAL,
                    training_time_seconds REAL,
                    data_size INTEGER,
                    INDEX idx_model (model_name)
                )
            """)
            
            # API usage statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS api_usage_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    api_name TEXT NOT NULL,
                    total_calls INTEGER,
                    error_count INTEGER,
                    avg_response_time REAL,
                    p95_response_time REAL,
                    INDEX idx_date_api (date, api_name)
                )
            """)
            
            # Alerts table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT,
                    api_name TEXT,
                    acknowledged BOOLEAN DEFAULT 0,
                    acknowledged_at TEXT,
                    resolved BOOLEAN DEFAULT 0,
                    resolved_at TEXT,
                    INDEX idx_severity (severity),
                    INDEX idx_resolved (resolved)
                )
            """)
            
            conn.commit()
            
        print("✅ Database initialized successfully")
    
    def is_connected(self) -> bool:
        """Check if database is accessible"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                return True
        except:
            return False
    
    # Initialization metadata
    def store_initialization_metadata(self, metadata: Dict[str, Any]):
        """Store system initialization metadata"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO initialization_metadata 
                (timestamp, data_file, total_rows, models_trained, features_count)
                VALUES (?, ?, ?, ?, ?)
            """, (
                metadata.get('timestamp'),
                metadata.get('data_file'),
                metadata.get('total_rows'),
                json.dumps(metadata.get('models_trained', [])),
                metadata.get('features_count')
            ))
    
    def get_latest_initialization(self) -> Optional[Dict]:
        """Get latest initialization metadata"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM initialization_metadata 
                ORDER BY timestamp DESC LIMIT 1
            """)
            row = cursor.fetchone()
            if row:
                return dict(row)
            return None
    
    # Upload metadata
    def store_upload_metadata(self, metadata: Dict[str, Any]):
        """Store file upload metadata"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO upload_metadata 
                (filename, size_bytes, upload_time, file_path)
                VALUES (?, ?, ?, ?)
            """, (
                metadata.get('filename'),
                metadata.get('size_bytes'),
                metadata.get('upload_time'),
                metadata.get('file_path')
            ))
    
    # Predictions
    def store_predictions(self, prediction_type: str, predictions: List[Dict]):
        """Store prediction results"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            timestamp = datetime.now().isoformat()
            
            for pred in predictions:
                cursor.execute("""
                    INSERT INTO predictions 
                    (timestamp, prediction_type, api_name, result, confidence, risk_level)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    timestamp,
                    prediction_type,
                    pred.get('api_name'),
                    json.dumps(pred),
                    pred.get('failure_probability') or pred.get('churn_probability'),
                    pred.get('risk_level')
                ))
    
    def get_predictions_history(self, 
                                prediction_type: Optional[str] = None,
                                limit: int = 100) -> List[Dict]:
        """Get prediction history"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if prediction_type:
                cursor.execute("""
                    SELECT * FROM predictions 
                    WHERE prediction_type = ?
                    ORDER BY timestamp DESC LIMIT ?
                """, (prediction_type, limit))
            else:
                cursor.execute("""
                    SELECT * FROM predictions 
                    ORDER BY timestamp DESC LIMIT ?
                """, (limit,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    # Forecasts
    def store_forecast(self, forecast: List[Dict]):
        """Store traffic forecast"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            generated_at = datetime.now().isoformat()
            
            for point in forecast:
                cursor.execute("""
                    INSERT INTO forecasts 
                    (generated_at, forecast_timestamp, predicted_calls, lower_bound, upper_bound)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    generated_at,
                    point.get('timestamp'),
                    point.get('predicted_calls'),
                    point.get('lower_bound'),
                    point.get('upper_bound')
                ))
    
    def get_forecast_accuracy(self, days_back: int = 7) -> Dict:
        """Calculate forecast accuracy by comparing predictions with actuals"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    AVG(ABS(predicted_calls - actual_calls)) as mae,
                    COUNT(*) as total_forecasts
                FROM forecasts
                WHERE actual_calls IS NOT NULL
                AND datetime(generated_at) >= datetime('now', '-' || ? || ' days')
            """, (days_back,))
            
            row = cursor.fetchone()
            if row:
                return dict(row)
            return {'mae': None, 'total_forecasts': 0}
    
    # Anomalies
    def store_anomalies(self, anomalies: List[Dict]):
        """Store detected anomalies"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            detected_at = datetime.now().isoformat()
            
            for anomaly in anomalies:
                # Determine severity based on anomaly score
                score = anomaly.get('anomaly_score', 0)
                if score > 0.8:
                    severity = 'critical'
                elif score > 0.6:
                    severity = 'high'
                elif score > 0.4:
                    severity = 'medium'
                else:
                    severity = 'low'
                
                cursor.execute("""
                    INSERT INTO anomalies 
                    (detected_at, api_name, response_time, status_code, 
                     anomaly_score, description, severity)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    anomaly.get('timestamp', detected_at),
                    anomaly.get('api_name'),
                    anomaly.get('response_time'),
                    anomaly.get('status_code'),
                    anomaly.get('anomaly_score'),
                    anomaly.get('description'),
                    severity
                ))
                
                # Create alert for high severity anomalies
                if severity in ['critical', 'high']:
                    self._create_alert(
                        alert_type='anomaly',
                        severity=severity,
                        title=f"Anomaly detected in {anomaly.get('api_name')}",
                        message=anomaly.get('description'),
                        api_name=anomaly.get('api_name')
                    )
    
    def get_unacknowledged_anomalies(self) -> List[Dict]:
        """Get anomalies that haven't been acknowledged"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM anomalies 
                WHERE acknowledged = 0 
                ORDER BY detected_at DESC
            """)
            return [dict(row) for row in cursor.fetchall()]
    
    def acknowledge_anomaly(self, anomaly_id: int):
        """Mark an anomaly as acknowledged"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE anomalies 
                SET acknowledged = 1 
                WHERE id = ?
            """, (anomaly_id,))
    
    # Query logs
    def log_query(self, query_text: str, result: Dict):
        """Log a natural language query"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            result_data = result.get('result', {})
            result_count = 0
            
            if isinstance(result_data, dict):
                result_count = len(result_data.get('predictions', [])) or \
                              len(result_data.get('forecast', [])) or \
                              len(result_data.get('anomalies', [])) or 1
            
            cursor.execute("""
                INSERT INTO query_logs 
                (timestamp, query_text, query_type, result_count, response_time_ms)
                VALUES (?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                query_text,
                result.get('query_type', 'unknown'),
                result_count,
                0  # Response time would be calculated by the API layer
            ))
    
    def get_query_history(self, limit: int = 50) -> List[Dict]:
        """Get query history"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM query_logs 
                ORDER BY timestamp DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
    
    # Health reports
    def store_report(self, report: Dict):
        """Store health report"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            summary = report.get('summary', {})
            recommendations = report.get('recommendations', [])
            
            cursor.execute("""
                INSERT INTO health_reports 
                (generated_at, report_data, summary_stats, recommendations)
                VALUES (?, ?, ?, ?)
            """, (
                report.get('generated_at', datetime.now().isoformat()),
                json.dumps(report),
                json.dumps(summary),
                json.dumps(recommendations)
            ))
    
    def get_latest_report(self) -> Optional[Dict]:
        """Get the most recent health report"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM health_reports 
                ORDER BY generated_at DESC LIMIT 1
            """)
            row = cursor.fetchone()
            if row:
                data = dict(row)
                data['report_data'] = json.loads(data['report_data'])
                return data
            return None
    
    # System metrics
    def store_metric(self, metric_name: str, metric_value: float, unit: str = ""):
        """Store a system metric"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO system_metrics 
                (timestamp, metric_name, metric_value, unit)
                VALUES (?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                metric_name,
                metric_value,
                unit
            ))
    
    def get_metrics(self, metric_name: str, hours_back: int = 24) -> List[Dict]:
        """Get metrics for a specific time period"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM system_metrics 
                WHERE metric_name = ?
                AND datetime(timestamp) >= datetime('now', '-' || ? || ' hours')
                ORDER BY timestamp DESC
            """, (metric_name, hours_back))
            return [dict(row) for row in cursor.fetchall()]
    
    # Model performance
    def store_model_performance(self, model_name: str, metrics: Dict):
        """Store model training performance metrics"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO model_performance 
                (timestamp, model_name, accuracy, precision_score, recall, 
                 f1_score, training_time_seconds, data_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                model_name,
                metrics.get('accuracy'),
                metrics.get('precision'),
                metrics.get('recall'),
                metrics.get('f1_score'),
                metrics.get('training_time'),
                metrics.get('data_size')
            ))
    
    def get_model_performance_history(self, model_name: str) -> List[Dict]:
        """Get historical performance for a model"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM model_performance 
                WHERE model_name = ?
                ORDER BY timestamp DESC
            """, (model_name,))
            return [dict(row) for row in cursor.fetchall()]
    
    # API usage statistics
    def store_daily_api_stats(self, date: str, api_name: str, stats: Dict):
        """Store daily API usage statistics"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO api_usage_stats 
                (date, api_name, total_calls, error_count, 
                 avg_response_time, p95_response_time)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                date,
                api_name,
                stats.get('total_calls'),
                stats.get('error_count'),
                stats.get('avg_response_time'),
                stats.get('p95_response_time')
            ))
    
    def get_api_stats_trend(self, api_name: str, days: int = 30) -> List[Dict]:
        """Get API statistics trend"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM api_usage_stats 
                WHERE api_name = ?
                AND date >= date('now', '-' || ? || ' days')
                ORDER BY date DESC
            """, (api_name, days))
            return [dict(row) for row in cursor.fetchall()]
    
    # Alerts
    def _create_alert(self, alert_type: str, severity: str, title: str, 
                     message: str, api_name: Optional[str] = None):
        """Create a new alert"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO alerts 
                (created_at, alert_type, severity, title, message, api_name)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                alert_type,
                severity,
                title,
                message,
                api_name
            ))
    
    def get_active_alerts(self, severity: Optional[str] = None) -> List[Dict]:
        """Get active (unresolved) alerts"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if severity:
                cursor.execute("""
                    SELECT * FROM alerts 
                    WHERE resolved = 0 AND severity = ?
                    ORDER BY created_at DESC
                """, (severity,))
            else:
                cursor.execute("""
                    SELECT * FROM alerts 
                    WHERE resolved = 0
                    ORDER BY created_at DESC
                """)
            
            return [dict(row) for row in cursor.fetchall()]
    
    def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE alerts 
                SET resolved = 1, resolved_at = ?
                WHERE id = ?
            """, (datetime.now().isoformat(), alert_id))
    
    # Utility methods
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # Count records in each table
            tables = [
                'predictions', 'forecasts', 'anomalies', 'query_logs',
                'health_reports', 'system_metrics', 'alerts'
            ]
            
            for table in tables:
                cursor.execute(f"SELECT COUNT(*) as count FROM {table}")
                row = cursor.fetchone()
                stats[f'{table}_count'] = row['count'] if row else 0
            
            # Database size
            cursor.execute("SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()")
            row = cursor.fetchone()
            stats['database_size_bytes'] = row['size'] if row else 0
            
            return stats
    
    def cleanup_old_data(self, days_to_keep: int = 90):
        """Clean up old data to keep database size manageable"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cutoff_date = f"datetime('now', '-{days_to_keep} days')"
            
            # Clean up old predictions
            cursor.execute(f"""
                DELETE FROM predictions 
                WHERE datetime(timestamp) < {cutoff_date}
            """)
            
            # Clean up old query logs
            cursor.execute(f"""
                DELETE FROM query_logs 
                WHERE datetime(timestamp) < {cutoff_date}
            """)
            
            # Clean up resolved alerts
            cursor.execute(f"""
                DELETE FROM alerts 
                WHERE resolved = 1 
                AND datetime(resolved_at) < {cutoff_date}
            """)
            
            conn.commit()
            print(f"✅ Cleaned up data older than {days_to_keep} days")


# Example usage
if __name__ == "__main__":
    db = DatabaseManager()
    
    # Test connection
    if db.is_connected():
        print("✅ Database connected successfully")
        
        # Get stats
        stats = db.get_database_stats()
        print(f"Database stats: {stats}")