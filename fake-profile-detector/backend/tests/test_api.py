"""
Integration tests for FastAPI endpoints
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "endpoints" in data


def test_health_endpoint():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "timestamp" in data


def test_list_profiles_endpoint():
    """Test list available profiles endpoint"""
    response = client.get("/profiles")
    assert response.status_code == 200
    data = response.json()
    assert "available_profiles" in data
    assert "count" in data


def test_predict_with_url_real_profile():
    """Test prediction with known real profile URL"""
    response = client.post(
        "/predict",
        json={"profile_url": "https://social.com/user1"}
    )
    
    # Model might not be loaded, so we accept both 200 and 503
    if response.status_code == 503:
        pytest.skip("Model not trained yet")
    
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "confidence" in data
    assert data["label"] in ["real", "fake"]
    assert 0 <= data["confidence"] <= 1


def test_predict_with_url_fake_profile():
    """Test prediction with known fake profile URL"""
    response = client.post(
        "/predict",
        json={"profile_url": "https://social.com/user7"}
    )
    
    if response.status_code == 503:
        pytest.skip("Model not trained yet")
    
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "confidence" in data


def test_predict_with_json():
    """Test prediction with profile JSON data"""
    profile_data = {
        "profile_json": {
            "username": "test_user",
            "bio": "Software engineer and coffee lover",
            "recent_posts": "Great day