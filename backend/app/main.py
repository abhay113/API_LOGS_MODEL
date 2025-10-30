"""
FastAPI Application for API Analytics System
Updated version with proper imports and structure
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import sys
import os
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import routes and database
from app.routes import router, set_instances, set_initialization_status
from app.database import DatabaseManager
from models.data_processor import APIDataProcessor
from models.ml_models import APIMLModels
from models.predictor import APIPredictionService

# Initialize FastAPI app
app = FastAPI(
    title="API Analytics & Prediction System",
    description="""
    ML-powered API monitoring, prediction, and analytics platform.
    
    ## Features
    - **Failure Prediction**: Predict which APIs are likely to fail
    - **Traffic Forecasting**: Forecast future API call volumes
    - **Anomaly Detection**: Identify unusual patterns automatically
    - **Performance Prediction**: Predict API response times
    - **Client Churn**: Identify at-risk clients
    - **Health Reports**: Comprehensive system health analysis
    - **Natural Language**: Ask questions in plain English
    
    ## Quick Start
    1. Call `/initialize` to load data and train models
    2. Use `/predict/*` endpoints for predictions
    3. Try `/query` for natural language questions
    4. Generate reports with `/report/health`
    
    ## Documentation
    - Interactive docs: `/docs` (you are here)
    - ReDoc: `/redoc`
    - OpenAPI spec: `/openapi.json`
    """,
    version="1.0.0",
    contact={
        "name": "API Analytics Team",
        "email": "support@example.com"
    },
    license_info={
        "name": "MIT"
    }
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
data_processor = None
ml_models = None
predictor = None
db_manager = None


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database and other services on startup"""
    global db_manager
    
    print("="*60)
    print("Starting API Analytics System")
    print("="*60)
    
    # Initialize database
    db_manager = DatabaseManager()
    
    # Set database instance in routes
    set_instances(data_processor, ml_models, predictor, db_manager)
    
    print("✅ System started successfully")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🔧 Initialize system: POST /initialize")
    print("="*60)


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("\n" + "="*60)
    print("Shutting down API Analytics System")
    print("="*60)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle all uncaught exceptions"""
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error_type": type(exc).__name__,
            "message": "An unexpected error occurred",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


# Include routers
app.include_router(router, prefix="", tags=["API"])


# Root endpoint (from routes will override this)
@app.get("/favicon.ico")
async def favicon():
    """Favicon endpoint to avoid 404 errors"""
    return JSONResponse(status_code=204, content=None)


# Additional utility endpoints
@app.get("/ping")
async def ping():
    """Simple ping endpoint for health checks"""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/version")
async def version():
    """Get API version information"""
    return {
        "version": "1.0.0",
        "api_name": "API Analytics System",
        "python_version": sys.version,
        "features": [
            "Failure Prediction",
            "Traffic Forecasting",
            "Anomaly Detection",
            "Performance Prediction",
            "Client Churn Prediction",
            "Health Reports",
            "Natural Language Queries"
        ]
    }


# Run the application
if __name__ == "__main__":
    import uvicorn
    
    print("""
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║     API Analytics & Prediction System                    ║
║     ML-Powered API Monitoring Platform                   ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        access_log=True
    )