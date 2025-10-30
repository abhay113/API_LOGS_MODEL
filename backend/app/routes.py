"""
API Routes - Separated from main.py for better organization
This file contains all API endpoint definitions
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Query, BackgroundTasks
from typing import List, Dict, Optional
from datetime import datetime
import os

from .models import (
    TrainingRequest, QueryRequest, ForecastRequest,
    PerformancePredictionRequest, StatusResponse,
    PredictionResponse, HealthReportResponse
)
from .database import DatabaseManager
from ..models.data_processor import APIDataProcessor
from ..models.ml_models import APIMLModels
from ..models.predictor import APIPredictionService

# Create router instance
router = APIRouter()

# Global instances (will be initialized by main.py)
data_processor: Optional[APIDataProcessor] = None
ml_models: Optional[APIMLModels] = None
predictor: Optional[APIPredictionService] = None
db_manager: Optional[DatabaseManager] = None
is_initialized = False


def set_instances(dp, mm, pred, db):
    """Set global instances (called from main.py)"""
    global data_processor, ml_models, predictor, db_manager
    data_processor = dp
    ml_models = mm
    predictor = pred
    db_manager = db


def set_initialization_status(status: bool):
    """Update initialization status"""
    global is_initialized
    is_initialized = status


@router.get("/", tags=["Health"])
async def root():
    """Root endpoint - API health check"""
    return {
        "service": "API Analytics System",
        "status": "running",
        "version": "1.0.0",
        "initialized": is_initialized,
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "initialize": "/initialize"
        }
    }


@router.get("/health", response_model=StatusResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint
    Returns system status and readiness
    """
    models_loaded = len(ml_models.models) if ml_models else 0
    
    return StatusResponse(
        status="healthy" if is_initialized else "not_initialized",
        is_initialized=is_initialized,
        message=f"System ready. {models_loaded} models loaded" if is_initialized else "Call /initialize first",
        details={
            "models_loaded": models_loaded,
            "database_connected": db_manager.is_connected() if db_manager else False,
            "data_rows": len(data_processor.df) if data_processor and data_processor.df is not None else 0
        }
    )


@router.post("/initialize", tags=["System"])
async def initialize_system(request: TrainingRequest, background_tasks: BackgroundTasks):
    """
    Initialize the system: Load data, train models, set up database
    
    This endpoint performs the following:
    1. Validates the data file path
    2. Loads and processes the CSV data
    3. Extracts features (50+ features automatically)
    4. Trains 5 ML models (or loads existing models)
    5. Initializes the prediction service
    6. Stores metadata in database
    
    Parameters:
    - file_path: Path to CSV file (default: backend/data/api_logs.csv)
    - retrain: Force retrain even if models exist (default: false)
    
    Returns:
    - Status, data summary, models loaded
    
    Note: First time initialization takes 1-3 minutes depending on data size
    """
    global data_processor, ml_models, predictor, is_initialized
    
    try:
        print("="*60)
        print("INITIALIZING SYSTEM")
        print("="*60)
        
        # 1. Validate file path
        if not os.path.exists(request.file_path):
            raise HTTPException(
                status_code=400,
                detail=f"Data file not found: {request.file_path}"
            )
        
        # 2. Initialize data processor
        data_processor = APIDataProcessor()
        
        # 3. Load and process data
        print(f"Loading data from: {request.file_path}")
        df = data_processor.process_pipeline(request.file_path)
        
        if len(df) < 100:
            raise HTTPException(
                status_code=400,
                detail="Not enough data. Need at least 100 rows for reliable predictions."
            )
        
        # 4. Initialize ML models
        ml_models = APIMLModels()
        
        # 5. Check if models exist and should load them
        model_dir = "backend/models/saved_models"
        models_existed = os.path.exists(f"{model_dir}/failure_prediction.pkl")
        
        if models_existed and not request.retrain:
            try:
                print("Loading existing models...")
                ml_models.load_models(model_dir)
                print("✅ Loaded existing models")
                training_info = "Loaded existing models"
            except Exception as e:
                print(f"⚠️ Could not load models: {str(e)}. Training new models...")
                request.retrain = True
        
        # 6. Train models if needed
        if request.retrain or not models_existed:
            print("Training new models (this may take 1-3 minutes)...")
            
            # Train in background for faster response
            training_results = ml_models.train_all_models(df, data_processor.feature_columns)
            ml_models.save_models(model_dir)
            
            training_info = {
                "status": "Models trained successfully",
                "failure_prediction_accuracy": training_results.get('failure_prediction', {}).get('metrics', {}).get('accuracy'),
                "traffic_forecast_mae": training_results.get('traffic_forecast', {}).get('mae'),
                "models_saved_to": model_dir
            }
        
        # 7. Initialize predictor service
        predictor = APIPredictionService(ml_models, data_processor)
        
        # 8. Initialize database and store metadata
        if db_manager:
            db_manager.store_initialization_metadata({
                "timestamp": datetime.now().isoformat(),
                "data_file": request.file_path,
                "total_rows": len(df),
                "models_trained": list(ml_models.models.keys()),
                "features_count": len(data_processor.feature_columns)
            })
        
        # 9. Set initialization flag
        set_initialization_status(True)
        
        # 10. Get data summary
        data_summary = data_processor.get_data_summary()
        
        print("="*60)
        print("✅ INITIALIZATION COMPLETE")
        print("="*60)
        
        return {
            "status": "success",
            "message": "System initialized successfully",
            "initialization_time": datetime.now().isoformat(),
            "data_summary": data_summary,
            "models_loaded": list(ml_models.models.keys()),
            "training_info": training_info,
            "next_steps": {
                "1": "Try predictions: GET /predict/failures",
                "2": "Forecast traffic: POST /forecast/traffic",
                "3": "Ask questions: POST /query",
                "4": "View docs: GET /docs"
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Initialization failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Initialization failed: {str(e)}"
        )


@router.post("/upload-data", tags=["Data Management"])
async def upload_data(file: UploadFile = File(...)):
    """
    Upload new CSV data file
    
    Accepts CSV file upload and saves it to the data directory.
    After upload, call /initialize to process the new data.
    """
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(
                status_code=400,
                detail="Only CSV files are supported"
            )
        
        # Save uploaded file
        file_path = f"backend/data/{file.filename}"
        os.makedirs("backend/data", exist_ok=True)
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Store upload metadata in database
        if db_manager:
            db_manager.store_upload_metadata({
                "filename": file.filename,
                "size_bytes": len(content),
                "upload_time": datetime.now().isoformat(),
                "file_path": file_path
            })
        
        return {
            "status": "success",
            "message": f"File uploaded successfully: {file.filename}",
            "file_path": file_path,
            "size_bytes": len(content),
            "next_step": "Call POST /initialize with this file_path to process the data"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.get("/predict/failures", response_model=PredictionResponse, tags=["Predictions"])
async def predict_failures(top_n: int = Query(10, ge=1, le=50, description="Number of top at-risk APIs to return")):
    """
    Predict which APIs are most likely to fail
    
    Uses XGBoost classifier trained on historical data to predict
    failure probability for each API.
    
    Returns:
    - List of APIs ranked by failure probability
    - Risk level (critical, high, medium, low)
    - Recent error rate and response time
    """
    if not is_initialized:
        raise HTTPException(
            status_code=400,
            detail="System not initialized. Call POST /initialize first"
        )
    
    try:
        predictions = predictor.predict_api_failures(top_n=top_n)
        
        # Store predictions in database
        if db_manager:
            db_manager.store_predictions("failure", predictions)
        
        return PredictionResponse(
            status="success",
            prediction_type="failure",
            predictions=predictions,
            count=len(predictions),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/forecast/traffic", tags=["Predictions"])
async def forecast_traffic(request: ForecastRequest):
    """
    Forecast API traffic for future hours
    
    Uses Prophet (Facebook's time series forecasting) to predict
    future API call volumes with confidence intervals.
    
    Parameters:
    - hours_ahead: Number of hours to forecast (1-168)
    
    Returns:
    - Hourly predictions with upper/lower bounds
    - Confidence intervals
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if request.hours_ahead > 168:
        raise HTTPException(
            status_code=400,
            detail="Maximum forecast horizon is 168 hours (7 days)"
        )
    
    try:
        forecast = predictor.forecast_traffic(hours_ahead=request.hours_ahead)
        
        # Store forecast in database
        if db_manager:
            db_manager.store_forecast(forecast)
        
        return {
            "status": "success",
            "forecast": forecast,
            "hours_ahead": request.hours_ahead,
            "generated_at": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/detect/anomalies", tags=["Predictions"])
async def detect_anomalies(
    lookback_hours: int = Query(1, ge=1, le=24, description="Hours to look back for anomalies")
):
    """
    Detect anomalies in recent API behavior
    
    Uses Isolation Forest algorithm to identify unusual patterns
    in API traffic, response times, and error rates.
    
    Parameters:
    - lookback_hours: How far back to check (1-24 hours)
    
    Returns:
    - List of anomalous events
    - Anomaly score (higher = more unusual)
    - Description of what's unusual
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        anomalies = predictor.detect_anomalies(lookback_hours=lookback_hours)
        
        # Store anomalies in database
        if db_manager and anomalies:
            db_manager.store_anomalies(anomalies)
        
        return {
            "status": "success",
            "anomalies": anomalies,
            "count": len(anomalies),
            "lookback_hours": lookback_hours,
            "severity": "high" if len(anomalies) > 5 else "medium" if len(anomalies) > 0 else "low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/performance", tags=["Predictions"])
async def predict_performance(request: PerformancePredictionRequest):
    """
    Predict API performance under given conditions
    
    Uses LightGBM regressor to predict response time based on
    current conditions and historical patterns.
    
    Parameters:
    - api_name: Name of the API
    - conditions: Optional conditions (hour, load, etc.)
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        prediction = predictor.predict_performance(
            api_name=request.api_name,
            conditions=request.conditions
        )
        
        if 'error' in prediction:
            raise HTTPException(status_code=404, detail=prediction['error'])
        
        return {
            "status": "success",
            "prediction": prediction
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predict/churn", tags=["Predictions"])
async def predict_churn(top_n: int = Query(10, ge=1, le=50)):
    """
    Identify clients at risk of churning
    
    Analyzes client behavior patterns to predict which clients
    are likely to stop using the API.
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        at_risk = predictor.identify_at_risk_clients(top_n=top_n)
        
        return {
            "status": "success",
            "at_risk_clients": at_risk,
            "count": len(at_risk),
            "recommendation": "Reach out to high-risk clients proactively"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/report/health", response_model=HealthReportResponse, tags=["Reports"])
async def health_report():
    """
    Generate comprehensive API health report
    
    Includes:
    - Overall system statistics
    - Per-API health rankings
    - Performance metrics (P50, P95, P99)
    - Error analysis
    - Traffic patterns
    - Actionable recommendations
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        report = predictor.generate_health_report()
        
        # Store report in database
        if db_manager:
            db_manager.store_report(report)
        
        return HealthReportResponse(
            status="success",
            report=report,
            generated_at=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", tags=["Natural Language"])
async def natural_language_query(request: QueryRequest):
    """
    Natural language query interface
    
    Ask questions in plain English and get intelligent responses.
    
    Example queries:
    - "What will be the API consumption tomorrow?"
    - "Which API is failing most?"
    - "Show me anomalies"
    - "Generate health report"
    - "Which clients are at risk?"
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        result = predictor.answer_query(request.query)
        
        # Log query in database
        if db_manager:
            db_manager.log_query(request.query, result)
        
        return {
            "status": "success",
            "query": request.query,
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats/summary", tags=["Statistics"])
async def get_summary_stats():
    """Get summary statistics of the data"""
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        summary = data_processor.get_data_summary()
        return {
            "status": "success",
            "summary": summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/apis/list", tags=["API Management"])
async def list_apis():
    """
    Get list of all APIs being monitored
    
    Returns basic statistics for each API:
    - Total calls
    - Error rate
    - Average response time
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        df = data_processor.df
        api_list = df.groupby('api_name').agg({
            'timestamp': 'count',
            'is_error': 'mean',
            'response_time': 'mean'
        }).reset_index()
        
        api_list.columns = ['api_name', 'total_calls', 'error_rate', 'avg_response_time']
        
        return {
            "status": "success",
            "apis": api_list.to_dict('records'),
            "count": len(api_list)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/apis/{api_name}/stats", tags=["API Management"])
async def get_api_stats(api_name: str):
    """
    Get detailed statistics for a specific API
    
    Returns comprehensive metrics including:
    - Total calls and errors
    - Response time percentiles
    - First and last call timestamps
    - Trend indicators
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        df = data_processor.df
        api_data = df[df['api_name'] == api_name]
        
        if len(api_data) == 0:
            raise HTTPException(
                status_code=404,
                detail=f"API '{api_name}' not found. Available APIs: {df['api_name'].unique().tolist()}"
            )
        
        stats = {
            "api_name": api_name,
            "total_calls": len(api_data),
            "error_count": int(api_data['is_error'].sum()),
            "error_rate": float(api_data['is_error'].mean()),
            "success_rate": float(1 - api_data['is_error'].mean()),
            "response_times": {
                "average": float(api_data['response_time'].mean()),
                "median": float(api_data['response_time'].median()),
                "min": float(api_data['response_time'].min()),
                "max": float(api_data['response_time'].max()),
                "p95": float(api_data['response_time'].quantile(0.95)),
                "p99": float(api_data['response_time'].quantile(0.99))
            },
            "timeline": {
                "first_call": api_data['timestamp'].min().isoformat(),
                "last_call": api_data['timestamp'].max().isoformat(),
                "active_days": (api_data['timestamp'].max() - api_data['timestamp'].min()).days
            }
        }
        
        return {
            "status": "success",
            "stats": stats
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/info", tags=["System"])
async def get_models_info():
    """
    Get information about trained models
    
    Returns:
    - Which models are loaded
    - Training metrics
    - Feature importance (where applicable)
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        models_info = {
            "models_loaded": list(ml_models.models.keys()),
            "features_count": len(data_processor.feature_columns),
            "feature_names": data_processor.feature_columns[:10],  # First 10
            "models_details": {}
        }
        
        # Add model-specific info
        for model_name in ml_models.models.keys():
            models_info["models_details"][model_name] = {
                "status": "loaded",
                "type": type(ml_models.models[model_name]).__name__
            }
        
        return {
            "status": "success",
            "info": models_info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrain", tags=["System"])
async def retrain_models(background_tasks: BackgroundTasks):
    """
    Retrain all models with current data
    
    Use this endpoint to refresh models with updated data.
    Training happens in background to avoid blocking.
    """
    if not is_initialized:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        # Add retraining task to background
        background_tasks.add_task(
            _retrain_models_task,
            data_processor.df,
            data_processor.feature_columns
        )
        
        return {
            "status": "success",
            "message": "Model retraining started in background",
            "estimated_time": "1-3 minutes"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _retrain_models_task(df, feature_columns):
    """Background task for retraining models"""
    try:
        print("Starting model retraining...")
        ml_models.train_all_models(df, feature_columns)
        ml_models.save_models("backend/models/saved_models")
        print("✅ Models retrained successfully")
    except Exception as e:
        print(f"❌ Retraining failed: {str(e)}")


# Export router
__all__ = ['router', 'set_instances', 'set_initialization_status']