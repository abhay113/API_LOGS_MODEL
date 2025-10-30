# backend/models/data_processor.py
"""
Data Processor for API Log Analytics
Handles data loading, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class APIDataProcessor:
    """Process and prepare API log data for machine learning"""
    
    def __init__(self):
        self.df = None
        self.feature_columns = []
        self.api_names = []
        self.client_ids = []
        
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load API logs from CSV file
        Handles various CSV formats and encodings
        """
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    print(f"✅ Loaded {len(df)} rows from {file_path}")
                    return df
                except UnicodeDecodeError:
                    continue
            
            raise Exception("Could not decode CSV file")
        except Exception as e:
            print(f"❌ Error loading CSV: {str(e)}")
            raise
    
    def parse_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse various timestamp formats
        Expected formats: 
        - "Sep 21, 2025 @ 23:29:54.760"
        - "2025-09-21 23:29:54.760"
        """
        timestamp_col = None
        for col in df.columns:
            if 'timestamp' in col.lower() or 'time' in col.lower() or 'date' in col.lower():
                timestamp_col = col
                break
        
        if timestamp_col is None:
            # If first column looks like timestamp
            timestamp_col = df.columns[0]
        
        # Use errors='coerce' to turn unparseable dates into NaT (Not a Time)
        df['timestamp'] = pd.to_datetime(df[timestamp_col], errors='coerce')
        
        # Remove rows where the timestamp could not be parsed
        df = df.dropna(subset=['timestamp'])
        
        print(f"✅ Parsed {len(df)} valid timestamps")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and normalize API log data
        """
        # Normalize column names
        df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')
        
        # Map common column names
        column_mapping = {
            'api_name': ['api_name', 'api', 'service', 'endpoint'],
            'status_code': ['status_code', 'status', 'http_code', 'response_code'],
            'response_time': ['time_to_serve_request', 'response_time', 'latency', 'duration'],
            'client_id': ['client_id', 'app_name', 'application'],
            'uri_path': ['request_uri_path', 'uri_path', 'path', 'endpoint_path']
        }
        
        for target_col, possible_names in column_mapping.items():
            for name in possible_names:
                if name in df.columns:
                    df.rename(columns={name: target_col}, inplace=True)
        
        # Handle missing values
        if 'api_name' in df.columns:
            df['api_name'] = df['api_name'].fillna('unknown')
        if 'client_id' in df.columns:
            # This will be handled more robustly in the aggregation step
            df['client_id'] = df['client_id'].fillna('anonymous')
        
        # Parse response time (handle various formats)
        if 'response_time' in df.columns:
            df['response_time'] = pd.to_numeric(df['response_time'], errors='coerce')
            median_rt = df['response_time'].median()
            df['response_time'].fillna(median_rt, inplace=True)
        
        # Parse status code
        if 'status_code' in df.columns:
            df['status_code'] = df['status_code'].astype(str)
            df['status_code_num'] = df['status_code'].str.extract(r'(\d{3})')[0]
            df['status_code_num'] = pd.to_numeric(df['status_code_num'], errors='coerce').fillna(200)
        
        print(f"✅ Cleaned data: {len(df)} rows, {len(df.columns)} columns")
        return df
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract and engineer features for machine learning
        """
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        if 'status_code_num' in df.columns:
            df['is_error'] = (df['status_code_num'] >= 400).astype(int)
        
        if 'response_time' in df.columns:
            df['is_slow'] = (df['response_time'] > 1000).astype(int)
        
        print(f"✅ Extracted base features")
        return df
    
    def create_aggregated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling window and aggregated features
        """
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Per API aggregations
        if 'api_name' in df.columns and 'is_error' in df.columns:
            api_stats = df.groupby('api_name').agg(
                api_error_rate=('is_error', 'mean'),
                api_total_calls=('timestamp', 'count')
            ).reset_index()
            df = df.merge(api_stats, on='api_name', how='left')
        
        # Per Client aggregations - THIS IS THE CRITICAL FIX
        if 'client_id' in df.columns:
            # Defensively handle multiple columns named 'client_id'
            try:
                if isinstance(df['client_id'], pd.DataFrame):
                    print("⚠️ Found multiple 'client_id' columns. Merging them.")
                    # Select all columns named 'client_id'
                    client_id_cols = df.loc[:, 'client_id']
                    # For each row, take the first non-null value across the duplicate columns
                    df['client_id_merged'] = client_id_cols.apply(
                        lambda row: next((item for item in row if pd.notna(item) and str(item).strip() != '(empty)'), 'anonymous'),
                        axis=1
                    )
                    # Drop the old multi-index 'client_id' and rename the new merged column
                    df = df.drop('client_id', axis=1)
                    df = df.rename(columns={'client_id_merged': 'client_id'})

                df['client_id'] = df['client_id'].fillna('anonymous').astype(str)

                client_stats = df.groupby('client_id').agg(
                    client_total_calls=('timestamp', 'count'),
                    client_error_rate=('is_error', 'mean'),
                    client_avg_response=('response_time', 'mean')
                ).reset_index()
                df = df.merge(client_stats, on='client_id', how='left')
            except Exception as e:
                print(f"❌ Could not process client features: {e}")
                # Continue without client features if there's an unrecoverable error
                pass
        
        # Rolling window features
        if 'api_name' in df.columns:
            df['rolling_error_rate'] = df.groupby('api_name')['is_error'].transform(
                lambda x: x.rolling(window=10, min_periods=1).mean()
            )
            df['rolling_avg_response'] = df.groupby('api_name')['response_time'].transform(
                lambda x: x.rolling(window=10, min_periods=1).mean()
            )
        
        print(f"✅ Created aggregated and rolling features")
        return df
    
    def prepare_for_training(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare final dataset for model training
        Returns cleaned dataframe and list of feature columns
        """
        feature_columns = [
            'hour', 'day_of_week', 'is_weekend',
            'api_error_rate', 'api_total_calls',
            'rolling_error_rate', 'rolling_avg_response',
            'response_time'
        ]
        
        # Add client features only if they were successfully created
        if 'client_total_calls' in df.columns:
            feature_columns.extend(['client_total_calls', 'client_error_rate', 'client_avg_response'])

        # Keep only features that actually exist in the dataframe
        self.feature_columns = [f for f in feature_columns if f in df.columns]
        
        # Fill any potential NaNs created during merges/rolling features
        df[self.feature_columns] = df[self.feature_columns].fillna(0)
        
        print(f"✅ Prepared {len(self.feature_columns)} features for training")
        return df, self.feature_columns
    
    def process_pipeline(self, file_path: str) -> pd.DataFrame:
        """
        Complete data processing pipeline
        """
        print("\n" + "="*60)
        print("  Starting Data Processing Pipeline")
        print("="*60)
        
        df = self.load_csv(file_path)
        df = self.parse_timestamp(df)
        df = self.clean_data(df)
        df = self.extract_features(df)
        df = self.create_aggregated_features(df)
        df, _ = self.prepare_for_training(df)
        
        self.df = df
        
        print("\n" + "="*60)
        print(f"✅ Processing Complete!")
        print(f"  - Total rows: {len(df)}")
        print(f"  - Total features: {len(self.feature_columns)}")
        print(f"  - Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print("="*60 + "\n")
        
        return df

    def get_data_summary(self) -> Dict:
        """Get summary statistics of processed data"""
        if self.df is None:
            return {}
        
        summary = {
            'total_records': len(self.df),
            'date_range': {
                'start': str(self.df['timestamp'].min()),
                'end': str(self.df['timestamp'].max())
            },
            'unique_apis': self.df['api_name'].nunique() if 'api_name' in self.df.columns else 0,
            'total_errors': int(self.df['is_error'].sum()) if 'is_error' in self.df.columns else 0,
            'error_rate': float(self.df['is_error'].mean()) if 'is_error' in self.df.columns else 0,
            'avg_response_time': float(self.df['response_time'].mean()) if 'response_time' in self.df.columns else 0,
            'features_created': len(self.feature_columns)
        }
        return summary