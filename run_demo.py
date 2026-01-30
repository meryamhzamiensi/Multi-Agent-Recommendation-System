#!/usr/bin/env python3
"""
One-click demo runner
"""
import subprocess
import sys
import os

def run_demo():
    print("🚀 Starting Multi-Agent Recommendation System Demo...")
    print()
    
    # Install dependencies if needed
    print("1. Checking dependencies...")
    try:
        import fastapi
        import uvicorn
        print("   ✅ Dependencies already installed")
    except ImportError:
        print("   📦 Installing dependencies...")
        subprocess.run([sys.executable, "-m", "pip", "install", "fastapi", "uvicorn", "sqlalchemy"])
    
    # Initialize database
    print("\n2. Initializing database...")
    try:
        subprocess.run([sys.executable, "scripts/init_database.py"], check=True)
        print("   ✅ Database initialized")
    except:
        print("   ⚠️ Could not initialize database (may already exist)")
    
    # Start the server
    print("\n3. Starting API server...")
    print("   🌐 Open http://localhost:8000/docs in your browser")
    print("   📍 Press Ctrl+C to stop the server")
    print()
    
    # Run the API server
    subprocess.run([sys.executable, "api_server.py"])

if __name__ == "__main__":
    run_demo()