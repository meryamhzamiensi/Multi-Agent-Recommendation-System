#!/usr/bin/env python3
"""
Initialize database and load datasets
Run this once before starting the API
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.database import init_db
from src.utils.data_loader import load_all_datasets

def main():
    print("\n" + "="*60)
    print("INITIALIZING DATABASE & LOADING DATA")
    print("="*60 + "\n")
    
    # Step 1: Initialize database
    print("📦 Step 1: Initializing database...")
    init_db()
    print("✅ Database initialized\n")
    
    # Step 2: Create data directory if needed
    os.makedirs("data", exist_ok=True)
    print("📁 Ensured data directory exists\n")
    
    # Step 3: Check dataset paths
    oulad_path = "data/oulad" if os.path.exists("data/oulad") else None
    ednet_path = "data/ednet" if os.path.exists("data/ednet") else None
    moodle_path = "data/moodle" if os.path.exists("data/moodle") else None

    if oulad_path:
        print(f"  📍 Found OULAD dataset at {oulad_path}")
    else:
        print("  ⚠️  OULAD dataset not found (optional)")

    if ednet_path:
        print(f"  📍 Found EdNet dataset at {ednet_path}")
    else:
        print("  ⚠️  EdNet dataset not found (optional)")

    if moodle_path:
        print(f"  📍 Found Moodle dataset at {moodle_path}")
    else:
        print("  ⚠️  Moodle dataset not found (optional)")

    # Step 4: Load datasets
    load_all_datasets(oulad_path, ednet_path, moodle_path)

    print("\n" + "="*60)
    print("✅ DATABASE INITIALIZATION COMPLETE!")
    print("="*60)
    print("\n📍 Database location: data/recommendations.db")
    print("\n🚀 You can now start the API:")
    print("   uvicorn src.api.main:app --reload --port 8000\n")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
