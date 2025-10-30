#!/usr/bin/env python3
"""
Complete Setup and Run Script for API Analytics System
This script handles everything automatically
"""

import os
import sys
import subprocess
import json
from pathlib import Path


class SetupManager:
    """Manages the complete setup process"""
    
    def __init__(self):
        self.base_dir = Path.cwd()
        self.backend_dir = self.base_dir / "backend"
        self.frontend_dir = self.base_dir / "frontend"
        
    def print_header(self, message):
        """Print formatted header"""
        print("\n" + "="*60)
        print(f"  {message}")
        print("="*60)
    
    def print_step(self, step_num, message):
        """Print step message"""
        print(f"\n[Step {step_num}] {message}")
    
    def create_directory_structure(self):
        """Create all necessary directories"""
        self.print_step(1, "Creating directory structure...")
        
        directories = [
            "backend/app",
            "backend/models",
            "backend/models/saved_models",
            "backend/data",
            "backend/utils",
            "frontend/src",
            "frontend/src/components",
            "frontend/src/services",
            "notebooks",
            "config",
            "tests"
        ]
        
        for directory in directories:
            path = self.base_dir / directory
            path.mkdir(parents=True, exist_ok=True)
            
            # Create __init__.py for Python packages
            if 'backend' in directory and directory != 'backend/data':
                init_file = path / "__init__.py"
                init_file.touch(exist_ok=True)
        
        print("✅ Directory structure created")
    
    def create_requirements_file(self):
        """Create requirements.txt"""
        self.print_step(2, "Creating requirements.txt...")
        
        requirements = """# Web Framework
fastapi==0.104.1
uvicorn[standard]==0.24.0
python-multipart==0.0.6

# Data Processing
pandas==2.1.3
numpy==1.26.2

# Machine Learning
scikit-learn==1.3.2
xgboost==2.0.2
prophet==1.1.5
lightgbm==4.1.0

# Database
sqlalchemy==2.0.23

# Utilities
python-dotenv==1.0.0
pydantic==2.5.2

# Testing
pytest==7.4.3
httpx==0.25.2
"""
        
        req_file = self.base_dir / "requirements.txt"
        req_file.write_text(requirements)
        print("✅ requirements.txt created")
    
    def install_dependencies(self):
        """Install Python dependencies"""
        self.print_step(3, "Installing Python dependencies...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                         check=True)
            print("✅ Dependencies installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"⚠️ Error installing dependencies: {e}")
            print("Please install manually: pip install -r requirements.txt")
    
    def create_sample_data(self):
        """Create sample API log data if none exists"""
        self.print_step(4, "Checking for data file...")
        
        data_file = self.backend_dir / "data" / "api_logs.csv"
        
        if data_file.exists():
            print(f"✅ Data file already exists: {data_file}")
            return
        
        print("Creating sample data...")
        
        import pandas as pd
        from datetime import datetime, timedelta
        import random
        
        # Generate sample data
        num_rows = 1000
        start_date = datetime.now() - timedelta(hours=3)
        
        api_names = ['validatetoken', 'soa-12c-services', 'jocata_service', 
                    'payment_service', 'user_service']
        status_codes = ['200 OK', '500', '400', '503']
        client_ids = [f'client_{i}' for i in range(1, 6)]
        
        data = []
        for i in range(num_rows):
            timestamp = start_date + timedelta(seconds=random.randint(0, 10800))
            api_name = random.choice(api_names)
            
            # Make some APIs fail more often
            if api_name in ['soa-12c-services', 'jocata_service']:
                status = random.choices(status_codes, weights=[0.3, 0.5, 0.1, 0.1])[0]
                response_time = random.uniform(5000, 60000) if '500' in status else random.uniform(30, 100)
            else:
                status = random.choices(status_codes, weights=[0.9, 0.05, 0.03, 0.02])[0]
                response_time = random.uniform(30, 200)
            
            data.append({
                'Timestamp': timestamp.strftime('%b %d, %Y @ %H:%M:%S.%f')[:-3],
                'API Name': api_name,
                'API Version': 'v1',
                'App Name': random.choice(client_ids) if random.random() > 0.3 else '',
                'Client ID': random.choice(client_ids) if random.random() > 0.5 else '',
                'Client IP': f'13.235.10.{random.randint(1, 255)}',
                'Status Code': status,
                'Time to Serve Request': response_time,
                'Request URI Path': f'/{api_name}/endpoint'
            })
        
        df = pd.DataFrame(data)
        df.to_csv(data_file, index=False)
        print(f"✅ Sample data created: {data_file}")
        print(f"   Generated {num_rows} rows of sample API logs")
    
    def create_env_file(self):
        """Create .env file"""
        self.print_step(5, "Creating .env file...")
        
        env_content = """# Application Settings
APP_NAME=API Analytics System
APP_VERSION=1.0.0
DEBUG=True

# Database
DATABASE_URL=sqlite:///./api_analytics.db

# Model Settings
MODEL_RETRAIN_INTERVAL=86400

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
"""
        
        env_file = self.base_dir / ".env"
        if not env_file.exists():
            env_file.write_text(env_content)
            print("✅ .env file created")
        else:
            print("✅ .env file already exists")
    
    def create_readme(self):
        """Create README.md"""
        self.print_step(6, "Creating README.md...")
        
        readme_content = """# API Analytics & Prediction System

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
curl -X POST "http://localhost:8000/initialize" \\
  -H "Content-Type: application/json" \\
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
curl -X POST "http://localhost:8000/forecast/traffic" \\
  -H "Content-Type: application/json" \\
  -d '{"hours_ahead": 24}'

# Natural language query
curl -X POST "http://localhost:8000/query" \\
  -H "Content-Type: application/json" \\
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
"""
        
        readme_file = self.base_dir / "README.md"
        readme_file.write_text(readme_content)
        print("✅ README.md created")
    
    def create_run_script(self):
        """Create a simple run script"""
        self.print_step(7, "Creating run script...")
        
        run_script = """#!/bin/bash
# Quick start script

echo "Starting API Analytics System..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the application
cd backend/app
python main.py
"""
        
        run_file = self.base_dir / "run.sh"
        run_file.write_text(run_script)
        run_file.chmod(0o755)
        print("✅ run.sh created")
    
    def print_next_steps(self):
        """Print next steps for user"""
        self.print_header("SETUP COMPLETE! 🎉")
        
        print("""
Next Steps:
-----------

1. Place your API log CSV file in: backend/data/api_logs.csv
   (Or the script has created sample data for you)

2. Start the backend server:
   cd backend/app
   python main.py

3. Initialize the system (in a new terminal):
   curl -X POST "http://localhost:8000/initialize" \\
     -H "Content-Type: application/json" \\
     -d '{"file_path": "backend/data/api_logs.csv"}'

4. Try some queries:
   - Visit http://localhost:8000/docs for interactive API docs
   - Use natural language: 
     curl -X POST "http://localhost:8000/query" \\
       -H "Content-Type: application/json" \\
       -d '{"query": "Which API is failing most?"}'

5. Access predictions:
   - Failures: http://localhost:8000/predict/failures
   - Traffic forecast: http://localhost:8000/forecast/traffic
   - Health report: http://localhost:8000/report/health

Sample Queries You Can Ask:
---------------------------
- "What will be the API consumption tomorrow?"
- "Which API is getting failure most of time?"
- "Show me anomalies in the last hour"
- "Generate health report"
- "Which clients are at risk of churning?"
- "Predict performance for payment_service"

Documentation:
--------------
- API Docs: http://localhost:8000/docs
- README: See README.md file

Happy Analyzing! 🚀
""")
    
    def run(self):
        """Run the complete setup"""
        self.print_header("API ANALYTICS SYSTEM - AUTOMATED SETUP")
        
        try:
            self.create_directory_structure()
            self.create_requirements_file()
            self.install_dependencies()
            self.create_sample_data()
            self.create_env_file()
            self.create_readme()
            self.create_run_script()
            self.print_next_steps()
            
        except Exception as e:
            print(f"\n❌ Setup failed: {str(e)}")
            sys.exit(1)


if __name__ == "__main__":
    setup = SetupManager()
    setup.run()