"""
SIMPLE WORKING API - No Dependencies Required
"""
import json
from datetime import datetime

# Mock data
MOCK_RECOMMENDATIONS = [
    {
        "id": "python_101",
        "title": "Python Programming Basics",
        "score": 0.92,
        "reason": "Perfect match for your skill level",
        "format": "video",
        "duration": "2 hours"
    },
    {
        "id": "ml_intro",
        "title": "Introduction to Machine Learning",
        "score": 0.88,
        "reason": "Aligns with your interest in AI",
        "format": "interactive",
        "duration": "3 hours"
    },
    {
        "id": "data_viz",
        "title": "Data Visualization with Python",
        "score": 0.85,
        "reason": "Builds on your Python skills",
        "format": "text",
        "duration": "1.5 hours"
    }
]

# Create a simple HTTP server without FastAPI
from http.server import HTTPServer, BaseHTTPRequestHandler

class RecommendationHandler(BaseHTTPRequestHandler):
    
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                "message": "Multi-Agent Recommendation System API",
                "version": "1.0.0",
                "endpoints": ["/health", "/recommendations"]
            }
            self.wfile.write(json.dumps(response).encode())
            
        elif self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "agents": ["profiling", "planning", "generator", "recommendation", "xai"]
            }
            self.wfile.write(json.dumps(response).encode())
            
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/recommendations':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode())
                student_id = data.get('student_id', 'anonymous')
                num_recs = data.get('num_recommendations', 3)
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                
                response = {
                    "status": "success",
                    "student_id": student_id,
                    "timestamp": datetime.now().isoformat(),
                    "recommendations": MOCK_RECOMMENDATIONS[:num_recs],
                    "method": "multi-agent-demo"
                }
                self.wfile.write(json.dumps(response, indent=2).encode())
                
            except:
                self.send_response(400)
                self.end_headers()

def run_server():
    print("=" * 60)
    print("🚀 MULTI-AGENT RECOMMENDATION SYSTEM - DEMO SERVER")
    print("=" * 60)
    print()
    print("🌐 Server running at: http://localhost:8080")
    print()
    print("📋 Available endpoints:")
    print("   GET  /          - API information")
    print("   GET  /health    - Health check")
    print("   POST /recommendations - Get recommendations")
    print()
    print("📝 Example curl commands:")
    print('   curl http://localhost:8080/health')
    print('   curl -X POST http://localhost:8080/recommendations -H "Content-Type: application/json" -d \'{"student_id": "test_student", "num_recommendations": 2}\'')
    print("=" * 60)
    
    server = HTTPServer(('localhost', 8080), RecommendationHandler)
    server.serve_forever()

if __name__ == "__main__":
    run_server()
    
    