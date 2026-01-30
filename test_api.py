#!/usr/bin/env python3
"""
Test script for Students API endpoints
Run this to verify your backend is working correctly
"""

import requests
import json
from datetime import datetime

BASE_URL = "http://localhost:8000"

def print_section(title):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def test_health():
    print_section("1. Testing Health Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_get_all_students():
    print_section("2. Testing GET All Students")
    try:
        response = requests.get(f"{BASE_URL}/api/profiles")
        print(f"Status Code: {response.status_code}")
        data = response.json()
        print(f"Total Students: {data.get('total', 0)}")
        print(f"Response: {json.dumps(data, indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_create_student():
    print_section("3. Testing POST Create Student")
    student_data = {
        "student_id": f"test_student_{int(datetime.now().timestamp())}",
        "name": "Test Student",
        "learning_style": "visual",
        "current_level": 2,
        "interests": ["Python", "AI", "Machine Learning"],
        "previous_courses": ["Intro to Programming", "Python Basics"]
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/profiles",
            json=student_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        if response.status_code in [200, 201]:
            return student_data["student_id"]
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_get_student(student_id):
    print_section("4. Testing GET Specific Student")
    try:
        response = requests.get(f"{BASE_URL}/api/profiles/{student_id}")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_update_student(student_id):
    print_section("5. Testing PUT Update Student")
    update_data = {
        "student_id": student_id,
        "name": "Updated Test Student",
        "learning_style": "kinesthetic",
        "current_level": 3,
        "interests": ["Python", "AI", "Deep Learning", "NLP"],
        "previous_courses": ["Intro to Programming", "Python Basics", "Advanced Python"]
    }
    
    try:
        response = requests.put(
            f"{BASE_URL}/api/profiles/{student_id}",
            json=update_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_delete_student(student_id):
    print_section("6. Testing DELETE Student")
    try:
        response = requests.delete(f"{BASE_URL}/api/profiles/{student_id}")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    print("\n" + "🚀 "*15)
    print("  Students API Test Suite")
    print("🚀 "*15 + "\n")
    
    print(f"Testing backend at: {BASE_URL}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = []
    
    # Test 1: Health Check
    results.append(("Health Check", test_health()))
    
    # Test 2: Get All Students
    results.append(("Get All Students", test_get_all_students()))
    
    # Test 3: Create Student
    student_id = test_create_student()
    results.append(("Create Student", student_id is not None))
    
    if student_id:
        # Test 4: Get Specific Student
        results.append(("Get Specific Student", test_get_student(student_id)))
        
        # Test 5: Update Student
        results.append(("Update Student", test_update_student(student_id)))
        
        # Test 6: Verify Update
        results.append(("Verify Update", test_get_student(student_id)))
        
        # Test 7: Delete Student
        results.append(("Delete Student", test_delete_student(student_id)))
    else:
        print("\n⚠️  Skipping tests that require a student ID")
    
    # Summary
    print_section("Test Summary")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\nResults: {passed}/{total} tests passed\n")
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    if passed == total:
        print("\n🎉 All tests passed! Your backend is working correctly.\n")
    else:
        print("\n⚠️  Some tests failed. Check the error messages above.\n")
    
    return passed == total

if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        exit(1)