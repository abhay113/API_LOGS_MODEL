#!/usr/bin/env python3
"""
Complete Testing Script for API Analytics System
Tests all endpoints and functionality
"""

import requests
import json
import time
from typing import Dict, Any


class SystemTester:
    """Test all system functionality"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.test_results = []
    
    def print_header(self, message):
        """Print formatted header"""
        print("\n" + "="*60)
        print(f"  {message}")
        print("="*60)
    
    def print_test(self, test_name, status, message=""):
        """Print test result"""
        symbol = "✅" if status else "❌"
        print(f"\n{symbol} {test_name}")
        if message:
            print(f"   {message}")
        self.test_results.append({"test": test_name, "passed": status})
    
    def make_request(self, method: str, endpoint: str, **kwargs) -> tuple:
        """Make HTTP request and handle errors"""
        try:
            url = f"{self.base_url}{endpoint}"
            response = requests.request(method, url, **kwargs)
            return True, response
        except Exception as e:
            return False, str(e)
    
    def test_health_check(self):
        """Test health check endpoint"""
        self.print_header("Testing Health Check")
        
        success, response = self.make_request("GET", "/")
        if success and response.status_code == 200:
            data = response.json()
            self.print_test("Health Check", True, f"Service: {data.get('service')}")
            return True
        else:
            self.print_test("Health Check", False, str(response))
            return False
    
    def test_initialization(self):
        """Test system initialization"""
        self.print_header("Testing System Initialization")
        
        payload = {
            "file_path": "backend/data/api_logs.csv",
            "retrain": False
        }
        
        print("Initializing system (this may take a minute)...")
        success, response = self.make_request("POST", "/initialize", json=payload, timeout=300)
        
        if success and response.status_code == 200:
            data = response.json()
            self.print_test("System Initialization", True, 
                          f"Models loaded: {len(data.get('models_loaded', []))}")
            print(f"\nData Summary:")
            print(json.dumps(data.get('data_summary', {}), indent=2))
            return True
        else:
            self.print_test("System Initialization", False, str(response))
            return False
    
    def test_failure_prediction(self):
        """Test failure prediction endpoint"""
        self.print_header("Testing Failure Prediction")
        
        success, response = self.make_request("GET", "/predict/failures?top_n=5")
        
        if success and response.status_code == 200:
            data = response.json()
            predictions = data.get('predictions', [])
            
            if predictions:
                self.print_test("Failure Prediction", True, 
                              f"Found {len(predictions)} at-risk APIs")
                print("\nTop 3 At-Risk APIs:")
                for i, api in enumerate(predictions[:3], 1):
                    print(f"{i}. {api['api_name']}: {api['failure_probability']:.2%} "
                         f"({api['risk_level']} risk)")
            else:
                self.print_test("Failure Prediction", True, "No at-risk APIs found")
            return True
        else:
            self.print_test("Failure Prediction", False, str(response))
            return False
    
    def test_traffic_forecast(self):
        """Test traffic forecasting endpoint"""
        self.print_header("Testing Traffic Forecast")
        
        payload = {"hours_ahead": 12}
        success, response = self.make_request("POST", "/forecast/traffic", json=payload)
        
        if success and response.status_code == 200:
            data = response.json()
            forecast = data.get('forecast', [])
            
            self.print_test("Traffic Forecast", True, 
                          f"Generated forecast for {len(forecast)} hours")
            
            if forecast:
                print("\nSample Forecast (first 3 hours):")
                for entry in forecast[:3]:
                    print(f"  {entry['timestamp']}: {entry['predicted_calls']} calls "
                         f"(range: {entry['lower_bound']}-{entry['upper_bound']})")
            return True
        else:
            self.print_test("Traffic Forecast", False, str(response))
            return False
    
    def test_anomaly_detection(self):
        """Test anomaly detection endpoint"""
        self.print_header("Testing Anomaly Detection")
        
        success, response = self.make_request("GET", "/detect/anomalies?lookback_hours=1")
        
        if success and response.status_code == 200:
            data = response.json()
            anomalies = data.get('anomalies', [])
            
            if anomalies:
                self.print_test("Anomaly Detection", True, 
                              f"Detected {len(anomalies)} anomalies")
                print("\nSample Anomalies:")
                for anomaly in anomalies[:3]:
                    print(f"  {anomaly['api_name']}: {anomaly['description']}")
            else:
                self.print_test("Anomaly Detection", True, "No anomalies detected")
            return True
        else:
            self.print_test("Anomaly Detection", False, str(response))
            return False
    
    def test_churn_prediction(self):
        """Test churn prediction endpoint"""
        self.print_header("Testing Churn Prediction")
        
        success, response = self.make_request("GET", "/predict/churn?top_n=5")
        
        if success and response.status_code == 200:
            data = response.json()
            at_risk = data.get('at_risk_clients', [])
            
            if at_risk:
                self.print_test("Churn Prediction", True, 
                              f"Found {len(at_risk)} at-risk clients")
                print("\nTop At-Risk Clients:")
                for client in at_risk[:3]:
                    print(f"  {client['client_id']}: {client['churn_probability']:.2%} "
                         f"({client['risk_level']} risk)")
            else:
                self.print_test("Churn Prediction", True, "No at-risk clients found")
            return True
        else:
            self.print_test("Churn Prediction", False, str(response))
            return False
    
    def test_health_report(self):
        """Test health report endpoint"""
        self.print_header("Testing Health Report")
        
        success, response = self.make_request("GET", "/report/health")
        
        if success and response.status_code == 200:
            data = response.json()
            report = data.get('report', {})
            summary = report.get('summary', {})
            
            self.print_test("Health Report", True, "Report generated successfully")
            print(f"\nSystem Summary:")
            print(f"  Total Requests: {summary.get('total_requests', 0)}")
            print(f"  Error Rate: {summary.get('error_rate', 0):.2%}")
            print(f"  Avg Response Time: {summary.get('avg_response_time', 0):.2f} ms")
            print(f"  Unique APIs: {summary.get('unique_apis', 0)}")
            
            recommendations = report.get('recommendations', [])
            if recommendations:
                print(f"\nRecommendations:")
                for i, rec in enumerate(recommendations, 1):
                    print(f"  {i}. {rec}")
            return True
        else:
            self.print_test("Health Report", False, str(response))
            return False
    
    def test_natural_language_queries(self):
        """Test natural language query endpoint"""
        self.print_header("Testing Natural Language Queries")
        
        queries = [
            "Which API is failing most?",
            "What will be the API consumption tomorrow?",
            "Show me the health report",
            "Detect anomalies"
        ]
        
        all_passed = True
        for query in queries:
            payload = {"query": query}
            success, response = self.make_request("POST", "/query", json=payload)
            
            if success and response.status_code == 200:
                data = response.json()
                query_type = data.get('result', {}).get('query_type', 'unknown')
                self.print_test(f"Query: '{query}'", True, f"Type: {query_type}")
            else:
                self.print_test(f"Query: '{query}'", False, str(response))
                all_passed = False
        
        return all_passed
    
    def test_api_list(self):
        """Test API list endpoint"""
        self.print_header("Testing API List")
        
        success, response = self.make_request("GET", "/apis/list")
        
        if success and response.status_code == 200:
            data = response.json()
            apis = data.get('apis', [])
            
            self.print_test("API List", True, f"Found {len(apis)} APIs")
            
            if apis:
                print("\nMonitored APIs:")
                for api in apis[:5]:
                    print(f"  - {api['api_name']}: {api['total_calls']} calls, "
                         f"{api['error_rate']:.2%} error rate")
            return True
        else:
            self.print_test("API List", False, str(response))
            return False
    
    def test_api_specific_stats(self):
        """Test API-specific stats endpoint"""
        self.print_header("Testing API-Specific Stats")
        
        # First get list of APIs
        success, response = self.make_request("GET", "/apis/list")
        if not success or response.status_code != 200:
            self.print_test("API Stats", False, "Could not get API list")
            return False
        
        apis = response.json().get('apis', [])
        if not apis:
            self.print_test("API Stats", False, "No APIs found")
            return False
        
        # Test stats for first API
        api_name = apis[0]['api_name']
        success, response = self.make_request("GET", f"/apis/{api_name}/stats")
        
        if success and response.status_code == 200:
            data = response.json()
            stats = data.get('stats', {})
            
            self.print_test(f"API Stats for '{api_name}'", True)
            print(f"\nStatistics:")
            print(f"  Total Calls: {stats.get('total_calls', 0)}")
            print(f"  Error Rate: {stats.get('error_rate', 0):.2%}")
            print(f"  Avg Response: {stats.get('avg_response_time', 0):.2f} ms")
            print(f"  P95 Response: {stats.get('p95_response_time', 0):.2f} ms")
            return True
        else:
            self.print_test(f"API Stats for '{api_name}'", False, str(response))
            return False
    
    def print_summary(self):
        """Print test summary"""
        self.print_header("TEST SUMMARY")
        
        total = len(self.test_results)
        passed = sum(1 for r in self.test_results if r['passed'])
        failed = total - passed
        
        print(f"\nTotal Tests: {total}")
        print(f"✅ Passed: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"Success Rate: {passed/total*100:.1f}%")
        
        if failed > 0:
            print("\nFailed Tests:")
            for result in self.test_results:
                if not result['passed']:
                    print(f"  - {result['test']}")
    
    def run_all_tests(self):
        """Run all tests in sequence"""
        self.print_header("STARTING COMPREHENSIVE SYSTEM TEST")
        
        print("\nThis will test all API endpoints and functionality.")
        print("Make sure the backend server is running on http://localhost:8000")
        print("\nStarting in 3 seconds...")
        time.sleep(3)
        
        # Run tests in order
        tests = [
            self.test_health_check,
            self.test_initialization,
            self.test_failure_prediction,
            self.test_traffic_forecast,
            self.test_anomaly_detection,
            self.test_churn_prediction,
            self.test_health_report,
            self.test_natural_language_queries,
            self.test_api_list,
            self.test_api_specific_stats
        ]
        
        for test in tests:
            try:
                test()
                time.sleep(1)  # Brief pause between tests
            except Exception as e:
                print(f"\n❌ Test failed with exception: {str(e)}")
                self.test_results.append({"test": test.__name__, "passed": False})
        
        # Print summary
        self.print_summary()
        
        self.print_header("TESTING COMPLETE")


def main():
    """Main function"""
    print("""
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║     API Analytics System - Comprehensive Test Suite      ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Check if server is running
    try:
        response = requests.get("http://localhost:8000/", timeout=2)
        print("✅ Server is running")
    except:
        print("❌ Server is not running!")
        print("\nPlease start the server first:")
        print("  cd backend/app")
        print("  python main.py")
        return
    
    # Run tests
    tester = SystemTester()
    tester.run_all_tests()


if __name__ == "__main__":
    main()