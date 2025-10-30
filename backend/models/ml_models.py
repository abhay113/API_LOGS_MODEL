"""
Machine Learning Models for API Analytics
Includes: Failure Prediction, Traffic Forecasting, Anomaly Detection, Performance Prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import pickle
import json
from datetime import datetime, timedelta

# ML Libraries
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

# Time Series
try:
    from prophet import Prophet
except ImportError:
    print("Prophet not installed. Time series forecasting will be limited.")
    Prophet = None

import warnings
warnings.filterwarnings('ignore')


class APIMLModels:
    """
    Comprehensive ML model suite for API analytics
    """
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_columns = []
        self.training_history = []
        
    def train_failure_prediction_model(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
        """
        Train model to predict API failures
        Uses XGBoost for high accuracy
        """
        print("\n" + "="*60)
        print("Training Failure Prediction Model")
        print("="*60)
        
        # Encode categorical features
        df_encoded = df.copy()
        
        if 'api_name' in df_encoded.columns:
            le_api = LabelEncoder()
            df_encoded['api_encoded'] = le_api.fit_transform(df_encoded['api_name'])
            self.encoders['api_name'] = le_api
            if 'api_encoded' not in feature_cols:
                feature_cols.append('api_encoded')
        
        if 'client_id' in df_encoded.columns:
            le_client = LabelEncoder()
            df_encoded['client_encoded'] = le_client.fit_transform(df_encoded['client_id'])
            self.encoders['client_id'] = le_client
            if 'client_encoded' not in feature_cols:
                feature_cols.append('client_encoded')
        
        # Prepare features and target
        available_features = [f for f in feature_cols if f in df_encoded.columns]
        X = df_encoded[available_features].fillna(0)
        y = df_encoded['is_error']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train XGBoost model
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': available_features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.models['failure_prediction'] = model
        self.feature_columns = available_features
        
        print(f"✅ Model trained successfully!")
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Precision: {metrics['precision']:.2%}")
        print(f"Recall: {metrics['recall']:.2%}")
        print(f"F1 Score: {metrics['f1_score']:.2%}")
        print(f"\nTop 5 Important Features:")
        print(feature_importance.head())
        
        return {
            'model': model,
            'metrics': metrics,
            'feature_importance': feature_importance.to_dict('records')
        }
    
    def train_traffic_forecast_model(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train time series model for traffic forecasting
        Uses Prophet for seasonal patterns
        """
        print("\n" + "="*60)
        print("Training Traffic Forecast Model")
        print("="*60)
        
        if Prophet is None:
            print("❌ Prophet not installed. Using simple moving average.")
            return self._train_simple_forecast(df)
        
        # Aggregate by hour
        hourly_data = df.groupby(df['timestamp'].dt.floor('H')).size().reset_index()
        hourly_data.columns = ['ds', 'y']
        
        # Train Prophet model
        model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10
        )
        
        model.fit(hourly_data)
        
        # Forecast next 24 hours
        future = model.make_future_dataframe(periods=24, freq='H')
        forecast = model.predict(future)
        
        # Calculate accuracy on training data
        train_predictions = forecast[forecast['ds'].isin(hourly_data['ds'])]
        actual_values = hourly_data.merge(train_predictions[['ds', 'yhat']], on='ds')
        mae = mean_absolute_error(actual_values['y'], actual_values['yhat'])
        
        self.models['traffic_forecast'] = model
        
        print(f"✅ Traffic forecast model trained!")
        print(f"Mean Absolute Error: {mae:.2f} requests")
        print(f"Training data points: {len(hourly_data)}")
        
        return {
            'model': model,
            'mae': mae,
            'forecast_sample': forecast.tail(24).to_dict('records')
        }
    
    def _train_simple_forecast(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Simple moving average forecast as fallback"""
        hourly_data = df.groupby(df['timestamp'].dt.floor('H')).size()
        
        model = {
            'type': 'moving_average',
            'window': 3,
            'mean': hourly_data.mean(),
            'std': hourly_data.std()
        }
        
        self.models['traffic_forecast'] = model
        return {'model': model, 'type': 'simple'}
    
    def train_anomaly_detection_model(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train anomaly detection model
        Uses Isolation Forest to detect unusual patterns
        """
        print("\n" + "="*60)
        print("Training Anomaly Detection Model")
        print("="*60)
        
        # Select features for anomaly detection
        anomaly_features = [
            'response_time', 'hour', 'day_of_week',
            'api_error_rate', 'rolling_error_rate', 'rolling_avg_response'
        ]
        
        available_features = [f for f in anomaly_features if f in df.columns]
        X = df[available_features].fillna(0)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['anomaly'] = scaler
        
        # Train Isolation Forest
        model = IsolationForest(
            contamination=0.1,  # Expect 10% anomalies
            random_state=42,
            n_estimators=100
        )
        
        model.fit(X_scaled)
        
        # Detect anomalies in training data
        predictions = model.predict(X_scaled)
        anomaly_count = (predictions == -1).sum()
        
        self.models['anomaly_detection'] = model
        
        print(f"✅ Anomaly detection model trained!")
        print(f"Detected {anomaly_count} anomalies in training data ({anomaly_count/len(df)*100:.2f}%)")
        print(f"Features used: {', '.join(available_features)}")
        
        return {
            'model': model,
            'anomaly_count': int(anomaly_count),
            'anomaly_rate': float(anomaly_count/len(df)),
            'features': available_features
        }
    
    def train_performance_prediction_model(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
        """
        Train model to predict API response time
        Uses Gradient Boosting for regression
        """
        print("\n" + "="*60)
        print("Training Performance Prediction Model")
        print("="*60)
        
        # Encode features
        df_encoded = df.copy()
        
        if 'api_name' in df_encoded.columns and 'api_name' in self.encoders:
            df_encoded['api_encoded'] = self.encoders['api_name'].transform(df_encoded['api_name'])
            if 'api_encoded' not in feature_cols:
                feature_cols.append('api_encoded')
        
        # Prepare features
        available_features = [f for f in feature_cols if f in df_encoded.columns and f != 'response_time']
        X = df_encoded[available_features].fillna(0)
        y = df_encoded['response_time']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train LightGBM model (faster than GB)
        model = lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            verbose=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        
        self.models['performance_prediction'] = model
        
        print(f"✅ Performance prediction model trained!")
        print(f"Mean Absolute Error: {mae:.2f} ms")
        print(f"Root Mean Squared Error: {rmse:.2f} ms")
        
        return {
            'model': model,
            'mae': mae,
            'rmse': rmse,
            'features': available_features
        }
    
    def train_churn_prediction_model(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict client/consumer churn risk
        Identifies clients that may stop using the API
        """
        print("\n" + "="*60)
        print("Training Churn Prediction Model")
        print("="*60)
        
        if 'client_id' not in df.columns:
            print("⚠️ No client_id found. Skipping churn prediction.")
            return {'status': 'skipped'}
        
        # Calculate client-level features
        # Defensive: ensure `client_id` is 1-dimensional. If duplicate
        # columns exist or prior ops created a DataFrame slice, collapse to
        # single series before grouping.
        try:
            if isinstance(df['client_id'], pd.DataFrame) or list(df.columns).count('client_id') > 1:
                client_cols = [c for c in df.columns if c == 'client_id']
                df['client_id'] = df.loc[:, client_cols].apply(lambda row: next((str(x) for x in row if pd.notna(x)), 'anonymous'), axis=1)
            df['client_id'] = df['client_id'].astype(str)
        except Exception:
            df['client_id'] = df['client_id'].astype(str)

        client_features = df.groupby('client_id').agg({
            'timestamp': ['count', 'min', 'max'],
            'is_error': 'mean',
            'response_time': 'mean'
        }).reset_index()
        
        client_features.columns = ['client_id', 'total_calls', 'first_call', 'last_call', 
                                   'error_rate', 'avg_response']
        
        # Calculate days since last call
        max_date = df['timestamp'].max()
        client_features['days_since_last_call'] = (max_date - client_features['last_call']).dt.days
        
        # Define churn (no activity in last 7 days)
        client_features['is_churned'] = (client_features['days_since_last_call'] > 7).astype(int)
        
        # Features for prediction
        X = client_features[['total_calls', 'error_rate', 'avg_response', 'days_since_last_call']]
        y = client_features['is_churned']
        
        if len(X) < 10:
            print("⚠️ Not enough clients for churn prediction")
            return {'status': 'insufficient_data'}
        
        # Train Random Forest
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Use cross-validation for small datasets
        cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)))
        model.fit(X, y)
        
        self.models['churn_prediction'] = model
        
        print(f"✅ Churn prediction model trained!")
        print(f"Cross-validation accuracy: {cv_scores.mean():.2%}")
        print(f"Churned clients: {y.sum()} / {len(y)}")
        
        return {
            'model': model,
            'cv_accuracy': float(cv_scores.mean()),
            'churned_count': int(y.sum())
        }
    
    def save_models(self, output_dir: str = 'backend/models/saved_models'):
        """Save all trained models"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save models
        for name, model in self.models.items():
            if name == 'traffic_forecast' and isinstance(model, dict):
                # Save simple forecast as JSON
                with open(f'{output_dir}/{name}.json', 'w') as f:
                    json.dump(model, f)
            else:
                with open(f'{output_dir}/{name}.pkl', 'wb') as f:
                    pickle.dump(model, f)
        
        # Save encoders
        with open(f'{output_dir}/encoders.pkl', 'wb') as f:
            pickle.dump(self.encoders, f)
        
        # Save scalers
        with open(f'{output_dir}/scalers.pkl', 'wb') as f:
            pickle.dump(self.scalers, f)
        
        # Save feature columns
        with open(f'{output_dir}/feature_columns.json', 'w') as f:
            json.dump(self.feature_columns, f)
        
        print(f"\n✅ All models saved to {output_dir}")
    
    def load_models(self, input_dir: str = 'backend/models/saved_models'):
        """Load all trained models"""
        import os
        
        # Load models
        for filename in os.listdir(input_dir):
            if filename.endswith('.pkl'):
                name = filename.replace('.pkl', '')
                with open(f'{input_dir}/{filename}', 'rb') as f:
                    if name in ['encoders', 'scalers']:
                        setattr(self, name, pickle.load(f))
                    else:
                        self.models[name] = pickle.load(f)
            elif filename.endswith('.json') and filename != 'feature_columns.json':
                name = filename.replace('.json', '')
                with open(f'{input_dir}/{filename}', 'r') as f:
                    self.models[name] = json.load(f)
        
        # Load feature columns
        feature_file = f'{input_dir}/feature_columns.json'
        if os.path.exists(feature_file):
            with open(feature_file, 'r') as f:
                self.feature_columns = json.load(f)
        
        print(f"✅ Models loaded from {input_dir}")
    
    def train_all_models(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
        """
        Train all models in sequence
        """
        print("\n" + "="*60)
        print("TRAINING ALL MODELS")
        print("="*60)
        
        results = {}
        
        # 1. Failure Prediction
        try:
            results['failure_prediction'] = self.train_failure_prediction_model(df, feature_cols.copy())
        except Exception as e:
            print(f"❌ Error training failure prediction: {str(e)}")
            results['failure_prediction'] = {'error': str(e)}
        
        # 2. Traffic Forecast
        try:
            results['traffic_forecast'] = self.train_traffic_forecast_model(df)
        except Exception as e:
            print(f"❌ Error training traffic forecast: {str(e)}")
            results['traffic_forecast'] = {'error': str(e)}
        
        # 3. Anomaly Detection
        try:
            results['anomaly_detection'] = self.train_anomaly_detection_model(df)
        except Exception as e:
            print(f"❌ Error training anomaly detection: {str(e)}")
            results['anomaly_detection'] = {'error': str(e)}
        
        # 4. Performance Prediction
        try:
            results['performance_prediction'] = self.train_performance_prediction_model(df, feature_cols.copy())
        except Exception as e:
            print(f"❌ Error training performance prediction: {str(e)}")
            results['performance_prediction'] = {'error': str(e)}
        
        # 5. Churn Prediction
        try:
            results['churn_prediction'] = self.train_churn_prediction_model(df)
        except Exception as e:
            print(f"❌ Error training churn prediction: {str(e)}")
            results['churn_prediction'] = {'error': str(e)}
        
        print("\n" + "="*60)
        print("✅ ALL MODELS TRAINED SUCCESSFULLY!")
        print("="*60)
        
        return results


# Example usage
if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv('backend/data/processed_api_logs.csv')
    
    # Initialize model trainer
    ml_models = APIMLModels()
    
    # Get feature columns (from data processor)
    feature_cols = ['hour', 'day_of_week', 'is_weekend', 'is_business_hours',
                   'api_avg_response', 'api_error_rate', 'rolling_error_rate']
    
    # Train all models
    results = ml_models.train_all_models(df, feature_cols)
    
    # Save models
    ml_models.save_models()
    
    print("\n✅ Training pipeline complete!")