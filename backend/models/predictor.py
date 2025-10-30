"""
Prediction Service
Provides predictions and insights using trained models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import json


class APIPredictionService:
    """
    Service for making predictions and generating insights
    """
    
    def __init__(self, ml_models, data_processor):
        self.ml_models = ml_models
        self.data_processor = data_processor
        self.df = data_processor.df
        
    def predict_api_failures(self, top_n: int = 10) -> List[Dict]:
        """
        Predict which APIs are most likely to fail
        """
        model = self.ml_models.models.get('failure_prediction')
        if not model:
            return []
        
        # Get latest data for each API
        latest_per_api = self.df.groupby('api_name').tail(5)
        
        results = []
        
        for api_name in self.df['api_name'].unique():
            api_data = latest_per_api[latest_per_api['api_name'] == api_name]
            
            if len(api_data) == 0:
                continue
            
            # Prepare features
            features = api_data[self.ml_models.feature_columns].fillna(0).mean().values.reshape(1, -1)
            
            # Predict failure probability
            try:
                failure_prob = model.predict_proba(features)[0][1]
                
                results.append({
                    'api_name': api_name,
                    'failure_probability': round(float(failure_prob), 4),
                    'risk_level': self._get_risk_level(failure_prob),
                    'recent_error_rate': float(api_data['is_error'].mean()),
                    'avg_response_time': float(api_data['response_time'].mean()),
                    'total_calls': int(len(api_data))
                })
            except Exception as e:
                print(f"Error predicting for {api_name}: {str(e)}")
                continue
        
        # Sort by failure probability
        results.sort(key=lambda x: x['failure_probability'], reverse=True)
        
        return results[:top_n]
    
    def forecast_traffic(self, hours_ahead: int = 24) -> List[Dict]:
        """
        Forecast API traffic for future hours
        """
        model = self.ml_models.models.get('traffic_forecast')
        if not model:
            return []
        
        try:
            # If Prophet model
            if hasattr(model, 'predict'):
                future = model.make_future_dataframe(periods=hours_ahead, freq='H')
                forecast = model.predict(future)
                
                # Get only future predictions
                last_timestamp = self.df['timestamp'].max()
                future_forecast = forecast[forecast['ds'] > last_timestamp].head(hours_ahead)
                
                results = []
                for _, row in future_forecast.iterrows():
                    results.append({
                        'timestamp': row['ds'].isoformat(),
                        'predicted_calls': int(max(0, row['yhat'])),
                        'lower_bound': int(max(0, row['yhat_lower'])),
                        'upper_bound': int(max(0, row['yhat_upper']))
                    })
                
                return results
            
            # If simple moving average
            elif isinstance(model, dict):
                hourly_avg = model['mean']
                hourly_std = model['std']
                
                results = []
                start_time = self.df['timestamp'].max() + timedelta(hours=1)
                
                for i in range(hours_ahead):
                    timestamp = start_time + timedelta(hours=i)
                    predicted = int(hourly_avg)
                    
                    results.append({
                        'timestamp': timestamp.isoformat(),
                        'predicted_calls': predicted,
                        'lower_bound': int(max(0, predicted - hourly_std)),
                        'upper_bound': int(predicted + hourly_std)
                    })
                
                return results
        
        except Exception as e:
            print(f"Error forecasting traffic: {str(e)}")
            return []
    
    def detect_anomalies(self, lookback_hours: int = 1) -> List[Dict]:
        """
        Detect anomalies in recent API behavior
        """
        model = self.ml_models.models.get('anomaly_detection')
        scaler = self.ml_models.scalers.get('anomaly')
        
        if not model or not scaler:
            return []
        
        # Get recent data
        cutoff_time = self.df['timestamp'].max() - timedelta(hours=lookback_hours)
        recent_data = self.df[self.df['timestamp'] >= cutoff_time].copy()
        
        # Prepare features
        anomaly_features = [
            'response_time', 'hour', 'day_of_week',
            'api_error_rate', 'rolling_error_rate', 'rolling_avg_response'
        ]
        available_features = [f for f in anomaly_features if f in recent_data.columns]
        X = recent_data[available_features].fillna(0)
        X_scaled = scaler.transform(X)
        
        # Detect anomalies
        predictions = model.predict(X_scaled)
        recent_data['is_anomaly'] = predictions == -1
        
        # Get anomalous records
        anomalies = recent_data[recent_data['is_anomaly']]
        
        results = []
        for _, row in anomalies.iterrows():
            results.append({
                'timestamp': row['timestamp'].isoformat(),
                'api_name': row['api_name'],
                'response_time': float(row['response_time']),
                'status_code': str(row['status_code']),
                'anomaly_score': self._calculate_anomaly_score(row, recent_data),
                'description': self._generate_anomaly_description(row)
            })
        
        return results
    
    def predict_performance(self, api_name: str, conditions: Dict = None) -> Dict:
        """
        Predict API performance under given conditions
        """
        model = self.ml_models.models.get('performance_prediction')
        if not model:
            return {}
        
        # Get typical features for this API
        api_data = self.df[self.df['api_name'] == api_name].tail(10)
        
        if len(api_data) == 0:
            return {'error': 'API not found'}
        
        # Prepare features
        features = api_data[self.ml_models.feature_columns].fillna(0).mean()
        
        # Override with provided conditions
        if conditions:
            for key, value in conditions.items():
                if key in features.index:
                    features[key] = value
        
        # Predict
        try:
            predicted_time = model.predict(features.values.reshape(1, -1))[0]
            
            return {
                'api_name': api_name,
                'predicted_response_time': float(predicted_time),
                'current_avg_response_time': float(api_data['response_time'].mean()),
                'conditions': conditions or {}
            }
        except Exception as e:
            return {'error': str(e)}
    
    def identify_at_risk_clients(self, top_n: int = 10) -> List[Dict]:
        """
        Identify clients at risk of churning
        """
        model = self.ml_models.models.get('churn_prediction')
        if not model:
            return []
        
        if 'client_id' not in self.df.columns:
            return []
        
        # Calculate client features
        max_date = self.df['timestamp'].max()
        
        client_features = self.df.groupby('client_id').agg({
            'timestamp': ['count', 'max'],
            'is_error': 'mean',
            'response_time': 'mean'
        }).reset_index()
        
        client_features.columns = ['client_id', 'total_calls', 'last_call', 
                                   'error_rate', 'avg_response']
        
        client_features['days_since_last_call'] = (max_date - client_features['last_call']).dt.days
        
        # Predict churn risk
        X = client_features[['total_calls', 'error_rate', 'avg_response', 'days_since_last_call']]
        
        try:
            churn_prob = model.predict_proba(X)[:, 1]
            client_features['churn_probability'] = churn_prob
            
            # Sort by churn probability
            at_risk = client_features.sort_values('churn_probability', ascending=False).head(top_n)
            
            results = []
            for _, row in at_risk.iterrows():
                results.append({
                    'client_id': row['client_id'],
                    'churn_probability': round(float(row['churn_probability']), 4),
                    'risk_level': self._get_risk_level(row['churn_probability']),
                    'days_since_last_call': int(row['days_since_last_call']),
                    'total_calls': int(row['total_calls']),
                    'error_rate': round(float(row['error_rate']), 4)
                })
            
            return results
        except Exception as e:
            print(f"Error predicting churn: {str(e)}")
            return []
    
    def generate_health_report(self) -> Dict:
        """
        Generate comprehensive API health report
        """
        report = {
            'generated_at': datetime.now().isoformat(),
            'summary': self._generate_summary(),
            'api_rankings': self._rank_apis(),
            'performance_metrics': self._calculate_performance_metrics(),
            'error_analysis': self._analyze_errors(),
            'traffic_patterns': self._analyze_traffic_patterns(),
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def answer_query(self, query: str) -> Dict:
        """
        Natural language query interface
        """
        query_lower = query.lower()
        
        # Traffic/consumption queries
        if any(word in query_lower for word in ['consumption', 'traffic', 'volume', 'calls']):
            if any(word in query_lower for word in ['future', 'forecast', 'predict', 'tomorrow', 'next']):
                # Extract hours ahead
                hours = 24
                if 'hour' in query_lower:
                    try:
                        hours = int([word for word in query.split() if word.isdigit()][0])
                    except:
                        pass
                
                forecast = self.forecast_traffic(hours_ahead=hours)
                return {
                    'query_type': 'traffic_forecast',
                    'result': forecast,
                    'summary': f"Forecasted traffic for next {hours} hours"
                }
            else:
                # Current traffic stats
                hourly_calls = self.df.groupby(self.df['timestamp'].dt.floor('H')).size()
                return {
                    'query_type': 'traffic_stats',
                    'result': {
                        'average_hourly_calls': float(hourly_calls.mean()),
                        'peak_hour_calls': int(hourly_calls.max()),
                        'current_hour_calls': int(hourly_calls.iloc[-1])
                    }
                }
        
        # Failure queries
        elif any(word in query_lower for word in ['fail', 'error', 'problem']):
            if 'most' in query_lower or 'which' in query_lower:
                failures = self.df[self.df['is_error']==1].groupby('api_name').size().sort_values(ascending=False)
                return {
                    'query_type': 'failure_analysis',
                    'result': {
                        'most_failing_api': failures.index[0] if len(failures) > 0 else 'None',
                        'failure_count': int(failures.iloc[0]) if len(failures) > 0 else 0,
                        'top_failing_apis': failures.head(5).to_dict()
                    }
                }
            else:
                predictions = self.predict_api_failures(top_n=5)
                return {
                    'query_type': 'failure_prediction',
                    'result': predictions,
                    'summary': 'APIs with highest failure risk'
                }
        
        # Performance queries
        elif any(word in query_lower for word in ['slow', 'performance', 'latency', 'response']):
            slow_apis = self.df.groupby('api_name')['response_time'].mean().sort_values(ascending=False)
            return {
                'query_type': 'performance_analysis',
                'result': {
                    'slowest_api': slow_apis.index[0],
                    'avg_response_time': float(slow_apis.iloc[0]),
                    'slowest_apis': slow_apis.head(5).to_dict()
                }
            }
        
        # Anomaly queries
        elif any(word in query_lower for word in ['anomal', 'unusual', 'suspicious', 'weird']):
            anomalies = self.detect_anomalies(lookback_hours=1)
            return {
                'query_type': 'anomaly_detection',
                'result': anomalies,
                'summary': f"Found {len(anomalies)} anomalies in last hour"
            }
        
        # Health/report queries
        elif any(word in query_lower for word in ['health', 'report', 'overview', 'status']):
            report = self.generate_health_report()
            return {
                'query_type': 'health_report',
                'result': report
            }
        
        # Churn queries
        elif any(word in query_lower for word in ['churn', 'client', 'user', 'customer']):
            at_risk = self.identify_at_risk_clients(top_n=5)
            return {
                'query_type': 'churn_prediction',
                'result': at_risk,
                'summary': f"Found {len(at_risk)} clients at risk"
            }
        
        else:
            return {
                'query_type': 'unknown',
                'message': 'I can help with: traffic forecasts, failure predictions, performance analysis, anomaly detection, health reports, and churn prediction.'
            }
    
    # Helper methods
    def _get_risk_level(self, probability: float) -> str:
        """Convert probability to risk level"""
        if probability > 0.7:
            return 'critical'
        elif probability > 0.4:
            return 'high'
        elif probability > 0.2:
            return 'medium'
        else:
            return 'low'
    
    def _calculate_anomaly_score(self, row, reference_data) -> float:
        """Calculate anomaly score"""
        response_deviation = abs(row['response_time'] - reference_data['response_time'].mean())
        normalized_score = min(response_deviation / reference_data['response_time'].std(), 1.0)
        return round(normalized_score, 4)
    
    def _generate_anomaly_description(self, row) -> str:
        """Generate human-readable anomaly description"""
        desc = []
        
        if row['is_error'] == 1:
            desc.append("Error response")
        
        if row['response_time'] > 10000:
            desc.append("Extremely slow response")
        elif row['response_time'] > 1000:
            desc.append("Slow response")
        
        return '; '.join(desc) if desc else "Unusual pattern detected"
    
    def _generate_summary(self) -> Dict:
        """Generate overall summary statistics"""
        return {
            'total_requests': len(self.df),
            'total_errors': int(self.df['is_error'].sum()),
            'error_rate': round(float(self.df['is_error'].mean()), 4),
            'avg_response_time': round(float(self.df['response_time'].mean()), 2),
            'unique_apis': int(self.df['api_name'].nunique()),
            'date_range': {
                'start': self.df['timestamp'].min().isoformat(),
                'end': self.df['timestamp'].max().isoformat()
            }
        }
    
    def _rank_apis(self) -> List[Dict]:
        """Rank APIs by health score"""
        api_stats = self.df.groupby('api_name').agg({
            'timestamp': 'count',
            'is_error': 'mean',
            'response_time': 'mean'
        }).reset_index()
        
        api_stats.columns = ['api_name', 'total_calls', 'error_rate', 'avg_response_time']
        
        # Calculate health score (0-100)
        api_stats['health_score'] = (
            (1 - api_stats['error_rate']) * 0.6 +
            (1 - np.minimum(api_stats['avg_response_time'] / 10000, 1)) * 0.4
        ) * 100
        
        api_stats = api_stats.sort_values('health_score', ascending=False)
        
        return api_stats.to_dict('records')
    
    def _calculate_performance_metrics(self) -> Dict:
        """Calculate performance metrics"""
        return {
            'p50_response_time': float(self.df['response_time'].quantile(0.5)),
            'p95_response_time': float(self.df['response_time'].quantile(0.95)),
            'p99_response_time': float(self.df['response_time'].quantile(0.99)),
            'max_response_time': float(self.df['response_time'].max())
        }
    
    def _analyze_errors(self) -> Dict:
        """Analyze error patterns"""
        errors = self.df[self.df['is_error'] == 1]
        
        if len(errors) == 0:
            return {'total_errors': 0}
        
        return {
            'total_errors': len(errors),
            'by_api': errors.groupby('api_name').size().to_dict(),
            'by_hour': errors.groupby('hour').size().to_dict(),
            'most_common_status': errors['status_code'].mode()[0] if len(errors) > 0 else None
        }
    
    def _analyze_traffic_patterns(self) -> Dict:
        """Analyze traffic patterns"""
        hourly = self.df.groupby('hour').size()
        daily = self.df.groupby('day_of_week').size()
        
        return {
            'peak_hour': int(hourly.idxmax()),
            'peak_hour_calls': int(hourly.max()),
            'busiest_day': int(daily.idxmax()),
            'weekend_vs_weekday': {
                'weekend': int(self.df[self.df['is_weekend']==1]['timestamp'].count()),
                'weekday': int(self.df[self.df['is_weekend']==0]['timestamp'].count())
            }
        }
    
    def _generate_recommendations(self) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Check error rate
        if self.df['is_error'].mean() > 0.1:
            recommendations.append("High error rate detected (>10%). Investigate failing APIs immediately.")
        
        # Check response time
        if self.df['response_time'].mean() > 5000:
            recommendations.append("Average response time is high (>5s). Consider optimization or scaling.")
        
        # Check for specific failing APIs
        failing_apis = self.df[self.df['is_error']==1].groupby('api_name').size()
        if len(failing_apis) > 0 and failing_apis.max() > 5:
            worst_api = failing_apis.idxmax()
            recommendations.append(f"API '{worst_api}' has repeated failures. Prioritize maintenance.")
        
        if not recommendations:
            recommendations.append("All systems operating normally. Continue monitoring.")
        
        return recommendations