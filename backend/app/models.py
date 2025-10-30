"""
Pydantic Models for Request/Response Validation
Defines all data models used in API endpoints
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


# Enums
class RiskLevel(str, Enum):
    """Risk level classification"""
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"


class QueryType(str, Enum):
    """Types of queries supported"""
    traffic_forecast = "traffic_forecast"
    failure_analysis = "failure_analysis"
    failure_prediction = "failure_prediction"
    performance_analysis = "performance_analysis"
    anomaly_detection = "anomaly_detection"
    health_report = "health_report"
    churn_prediction = "churn_prediction"
    unknown = "unknown"


# Request Models
class TrainingRequest(BaseModel):
    """Request model for system initialization"""
    file_path: Optional[str] = Field(
        default="backend/data/api_logs.csv",
        description="Path to the CSV log file"
    )
    retrain: bool = Field(
        default=False,
        description="Force retrain even if models exist"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "file_path": "backend/data/api_logs.csv",
                "retrain": False
            }
        }


class QueryRequest(BaseModel):
    """Request model for natural language queries"""
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Natural language question"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "Which API is failing most?"
            }
        }


class ForecastRequest(BaseModel):
    """Request model for traffic forecasting"""
    hours_ahead: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Number of hours to forecast (1-168)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "hours_ahead": 24
            }
        }


class PerformancePredictionRequest(BaseModel):
    """Request model for performance prediction"""
    api_name: str = Field(
        ...,
        description="Name of the API to predict performance for"
    )
    conditions: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional conditions (e.g., hour, load)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "api_name": "payment_service",
                "conditions": {
                    "hour": 14,
                    "day_of_week": 1
                }
            }
        }


class AnomalyRequest(BaseModel):
    """Request model for anomaly detection"""
    lookback_hours: int = Field(
        default=1,
        ge=1,
        le=24,
        description="Hours to look back"
    )


# Response Models
class StatusResponse(BaseModel):
    """Response model for status checks"""
    status: str
    is_initialized: bool
    message: str
    details: Optional[Dict[str, Any]] = None


class DataSummary(BaseModel):
    """Data summary statistics"""
    total_records: int
    date_range: Dict[str, str]
    unique_apis: int
    total_errors: int
    error_rate: float
    avg_response_time: float
    features_created: int


class APIPrediction(BaseModel):
    """Single API failure prediction"""
    api_name: str
    failure_probability: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    recent_error_rate: float = Field(ge=0, le=1)
    avg_response_time: float
    total_calls: int


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    status: str
    prediction_type: str
    predictions: List[Dict[str, Any]]
    count: int
    timestamp: str


class TrafficForecast(BaseModel):
    """Single traffic forecast point"""
    timestamp: str
    predicted_calls: int = Field(ge=0)
    lower_bound: int = Field(ge=0)
    upper_bound: int = Field(ge=0)


class TrafficForecastResponse(BaseModel):
    """Response model for traffic forecasts"""
    status: str
    forecast: List[TrafficForecast]
    hours_ahead: int
    generated_at: str


class Anomaly(BaseModel):
    """Single anomaly detection result"""
    timestamp: str
    api_name: str
    response_time: float
    status_code: str
    anomaly_score: float = Field(ge=0, le=1)
    description: str


class AnomalyResponse(BaseModel):
    """Response model for anomaly detection"""
    status: str
    anomalies: List[Anomaly]
    count: int
    lookback_hours: int
    severity: str


class ChurnPrediction(BaseModel):
    """Client churn prediction"""
    client_id: str
    churn_probability: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    days_since_last_call: int
    total_calls: int
    error_rate: float = Field(ge=0, le=1)


class ChurnResponse(BaseModel):
    """Response model for churn predictions"""
    status: str
    at_risk_clients: List[ChurnPrediction]
    count: int
    recommendation: str


class PerformancePrediction(BaseModel):
    """Performance prediction result"""
    api_name: str
    predicted_response_time: float
    current_avg_response_time: float
    conditions: Dict[str, Any]


class HealthSummary(BaseModel):
    """Overall health summary"""
    total_requests: int
    total_errors: int
    error_rate: float = Field(ge=0, le=1)
    avg_response_time: float
    unique_apis: int
    date_range: Dict[str, str]


class APIRanking(BaseModel):
    """API health ranking"""
    api_name: str
    total_calls: int
    error_rate: float = Field(ge=0, le=1)
    avg_response_time: float
    health_score: float = Field(ge=0, le=100)


class PerformanceMetrics(BaseModel):
    """Performance percentile metrics"""
    p50_response_time: float
    p95_response_time: float
    p99_response_time: float
    max_response_time: float


class ErrorAnalysis(BaseModel):
    """Error pattern analysis"""
    total_errors: int
    by_api: Dict[str, int]
    by_hour: Dict[str, int]
    most_common_status: Optional[str]


class TrafficPatterns(BaseModel):
    """Traffic pattern analysis"""
    peak_hour: int
    peak_hour_calls: int
    busiest_day: int
    weekend_vs_weekday: Dict[str, int]


class HealthReport(BaseModel):
    """Complete health report"""
    generated_at: str
    summary: HealthSummary
    api_rankings: List[APIRanking]
    performance_metrics: PerformanceMetrics
    error_analysis: ErrorAnalysis
    traffic_patterns: TrafficPatterns
    recommendations: List[str]


class HealthReportResponse(BaseModel):
    """Response model for health reports"""
    status: str
    report: Dict[str, Any]
    generated_at: str


class NLQueryResult(BaseModel):
    """Natural language query result"""
    query_type: QueryType
    result: Dict[str, Any]
    summary: Optional[str] = None


class NLQueryResponse(BaseModel):
    """Response model for NL queries"""
    status: str
    query: str
    result: NLQueryResult
    timestamp: str


class APIStats(BaseModel):
    """Detailed API statistics"""
    api_name: str
    total_calls: int
    error_count: int
    error_rate: float = Field(ge=0, le=1)
    success_rate: float = Field(ge=0, le=1)
    response_times: Dict[str, float]
    timeline: Dict[str, str]


class APIListItem(BaseModel):
    """API list item"""
    api_name: str
    total_calls: int
    error_rate: float = Field(ge=0, le=1)
    avg_response_time: float


class APIListResponse(BaseModel):
    """Response model for API list"""
    status: str
    apis: List[APIListItem]
    count: int


class ModelInfo(BaseModel):
    """Information about a trained model"""
    status: str
    type: str
    accuracy: Optional[float] = None
    features_used: Optional[int] = None


class ModelsInfoResponse(BaseModel):
    """Response model for models information"""
    status: str
    info: Dict[str, Any]


class UploadResponse(BaseModel):
    """Response model for file upload"""
    status: str
    message: str
    file_path: str
    size_bytes: int
    next_step: str


class InitializationResponse(BaseModel):
    """Response model for initialization"""
    status: str
    message: str
    initialization_time: str
    data_summary: DataSummary
    models_loaded: List[str]
    training_info: Any
    next_steps: Dict[str, str]


# Validation Models
class CSVValidation(BaseModel):
    """CSV file validation result"""
    is_valid: bool
    row_count: int
    column_count: int
    required_columns: List[str]
    missing_columns: List[str]
    errors: List[str]
    warnings: List[str]


# Database Models
class PredictionLog(BaseModel):
    """Log entry for predictions"""
    id: Optional[int] = None
    timestamp: datetime
    prediction_type: str
    api_name: Optional[str] = None
    result: Dict[str, Any]
    confidence: Optional[float] = None


class QueryLog(BaseModel):
    """Log entry for queries"""
    id: Optional[int] = None
    timestamp: datetime
    query_text: str
    query_type: str
    result_count: int
    response_time_ms: float


class AnomalyLog(BaseModel):
    """Log entry for detected anomalies"""
    id: Optional[int] = None
    detected_at: datetime
    api_name: str
    anomaly_type: str
    severity: str
    description: str
    response_time: float
    status_code: str


class SystemMetric(BaseModel):
    """System performance metric"""
    id: Optional[int] = None
    timestamp: datetime
    metric_name: str
    metric_value: float
    unit: str


# Error Models
class ErrorResponse(BaseModel):
    """Standard error response"""
    status: str = "error"
    error_type: str
    message: str
    detail: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ValidationError(BaseModel):
    """Validation error details"""
    field: str
    message: str
    value: Any


class ValidationErrorResponse(BaseModel):
    """Validation error response"""
    status: str = "error"
    error_type: str = "validation_error"
    message: str
    errors: List[ValidationError]
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


# Utility Models
class PaginationParams(BaseModel):
    """Pagination parameters"""
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=50, ge=1, le=100)
    
    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


class SortParams(BaseModel):
    """Sorting parameters"""
    sort_by: str = "timestamp"
    sort_order: str = Field(default="desc", pattern="^(asc|desc)$")


class FilterParams(BaseModel):
    """Filter parameters"""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    api_names: Optional[List[str]] = None
    min_error_rate: Optional[float] = Field(default=None, ge=0, le=1)
    max_response_time: Optional[float] = None


class TimeRange(BaseModel):
    """Time range for queries"""
    start: datetime
    end: datetime
    
    @validator('end')
    def end_after_start(cls, v, values):
        if 'start' in values and v <= values['start']:
            raise ValueError('end must be after start')
        return v


# Export all models
__all__ = [
    # Request Models
    'TrainingRequest', 'QueryRequest', 'ForecastRequest',
    'PerformancePredictionRequest', 'AnomalyRequest',
    
    # Response Models
    'StatusResponse', 'PredictionResponse', 'TrafficForecastResponse',
    'AnomalyResponse', 'ChurnResponse', 'HealthReportResponse',
    'NLQueryResponse', 'APIListResponse', 'ModelsInfoResponse',
    'UploadResponse', 'InitializationResponse',
    
    # Data Models
    'DataSummary', 'APIPrediction', 'TrafficForecast', 'Anomaly',
    'ChurnPrediction', 'PerformancePrediction', 'HealthReport',
    'APIStats', 'APIListItem', 'ModelInfo',
    
    # Database Models
    'PredictionLog', 'QueryLog', 'AnomalyLog', 'SystemMetric',
    
    # Error Models
    'ErrorResponse', 'ValidationError', 'ValidationErrorResponse',
    
    # Utility Models
    'PaginationParams', 'SortParams', 'FilterParams', 'TimeRange',
    
    # Enums
    'RiskLevel', 'QueryType'
]