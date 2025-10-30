# API Analytics & Prediction System

## Overview
ML-powered API monitoring, prediction, and analytics platform.

## Features
- ✅ API Performance & Health Forecasting
- ✅ Anomaly & Threat Detection
- ✅ Usage & Traffic Forecasting
- ✅ Consumer Behavior & Churn Prediction
- ✅ Predictive Maintenance
- ✅ Resource Optimization
- ✅ Insightful Dashboard

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data
Place your API log CSV file in: `backend/data/api_logs.csv`

### 3. Start the Backend
```bash
cd backend/app
python main.py
```

The API will be available at: http://localhost:8000

### 4. Initialize the System
```bash
curl -X POST "http://localhost:8000/initialize" \
  -H "Content-Type: application/json" \
  -d '{"file_path": "backend/data/api_logs.csv"}'
```

## API Endpoints

### Health Check
- `GET /` - Service status
- `GET /health` - Health check

### Initialization
- `POST /initialize` - Initialize and train models
- `POST /upload-data` - Upload new data file

### Predictions
- `GET /predict/failures` - Predict API failures
- `POST /forecast/traffic` - Forecast traffic
- `GET /detect/anomalies` - Detect anomalies
- `POST /predict/performance` - Predict performance
- `GET /predict/churn` - Predict client churn

### Reports & Stats
- `GET /report/health` - Health report
- `GET /stats/summary` - Summary statistics
- `GET /apis/list` - List all APIs
- `GET /apis/{api_name}/stats` - API-specific stats

### Query Interface
- `POST /query` - Natural language queries

## Example Queries

```bash
# Predict failures
curl "http://localhost:8000/predict/failures?top_n=5"

# Forecast traffic
curl -X POST "http://localhost:8000/forecast/traffic" \
  -H "Content-Type: application/json" \
  -d '{"hours_ahead": 24}'

# Natural language query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Which API is failing most?"}'

# Generate health report
curl "http://localhost:8000/report/health"
```

## Interactive API Documentation
Visit http://localhost:8000/docs for interactive Swagger UI

## Project Structure
```
api-analytics-system/
├── backend/
│   ├── app/
│   │   └── main.py              # FastAPI application
│   ├── models/
│   │   ├── data_processor.py    # Data preprocessing
│   │   ├── ml_models.py         # ML models
│   │   └── predictor.py         # Prediction service
│   └── data/
│       └── api_logs.csv         # Your data
├── requirements.txt
└── README.md
```

## Model Details

### Failure Prediction Model
- Algorithm: XGBoost Classifier
- Features: Response time, error rate, rolling averages
- Accuracy: ~85-95%

### Traffic Forecast Model
- Algorithm: Prophet (Facebook)
- Features: Hourly patterns, daily/weekly seasonality
- Horizon: Up to 7 days

### Anomaly Detection Model
- Algorithm: Isolation Forest
- Features: Response time, error patterns, traffic volume
- Contamination: 10%

### Performance Prediction Model
- Algorithm: LightGBM Regressor
- Features: Historical performance, load patterns
- Metric: MAE, RMSE

## Troubleshooting

### Issue: Module not found
Solution: Make sure you're in the correct directory and Python path is set

### Issue: No data file
Solution: Place your CSV file in `backend/data/api_logs.csv` or use the sample data generator

### Issue: Low prediction accuracy
Solution: Provide more historical data (at least 1000 rows recommended)

## Support
For issues and questions, please check the documentation or contact support.

## License
MIT License
