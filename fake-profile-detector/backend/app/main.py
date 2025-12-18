"""
FastAPI application for fake profile detection
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import json
import os
from datetime import datetime

from app.ml_model import ProfileDetectorModel

# Initialize FastAPI app
app = FastAPI(
    title="Fake Social Media Profile Detector API",
    description="ML-powered API to detect fake social media profiles",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model
model = ProfileDetectorModel()

# Load URL mapping
URL_MAPPING_PATH = "data/url_mapping.json"
url_mapping = {}
if os.path.exists(URL_MAPPING_PATH):
    with open(URL_MAPPING_PATH, 'r') as f:
        url_mapping = json.load(f)


# Pydantic models
class ProfileData(BaseModel):
    username: str
    bio: str
    recent_posts: str
    followers: int = Field(ge=0)
    following: int = Field(ge=0)
    posts_count: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    engagement_rate: float = Field(ge=0.0, le=1.0)
    verified: int = Field(ge=0, le=1)


class PredictRequest(BaseModel):
    profile_url: Optional[str] = None
    profile_json: Optional[ProfileData] = None


class PredictResponse(BaseModel):
    label: str
    confidence: float
    explanation: Dict[str, Any]
    details: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


class TrainResponse(BaseModel):
    status: str
    message: str
    metrics: Optional[Dict[str, float]] = None


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Fake Social Media Profile Detector API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "train": "/train",
            "predict": "/predict"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status"""
    return {
        "status": "healthy",
        "model_loaded": model.model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/train", response_model=TrainResponse, tags=["Training"])
async def train_model():
    """
    Trigger model training
    Note: In production, this should be a separate background job
    """
    try:
        import subprocess
        result = subprocess.run(
            ["python", "train_model.py"],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            # Reload the model
            model.load_model()
            
            return {
                "status": "success",
                "message": "Model trained successfully",
                "metrics": {
                    "training_completed": True
                }
            }
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Training failed: {result.stderr}"
            )
    
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=500,
            detail="Training timeout (>60s)"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Training error: {str(e)}"
        )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_profile(request: PredictRequest):
    """
    Predict if a profile is fake or real
    
    Accepts either:
    - profile_url: URL string (must exist in url_mapping.json)
    - profile_json: Complete profile data as JSON
    """
    
    # Check if model is loaded
    if model.model is None:
        try:
            model.load_model()
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet. Please call /train endpoint first."
            )
    
    # Get profile data
    profile_data = None
    
    if request.profile_url:
        # Look up URL in mapping
        if request.profile_url not in url_mapping:
            raise HTTPException(
                status_code=404,
                detail=f"Profile URL not found. Available URLs: {list(url_mapping.keys())}"
            )
        profile_data = url_mapping[request.profile_url]
    
    elif request.profile_json:
        # Use provided JSON data
        profile_data = request.profile_json.dict()
    
    else:
        raise HTTPException(
            status_code=400,
            detail="Either profile_url or profile_json must be provided"
        )
    
    # Make prediction
    try:
        result = model.predict(profile_data)
        return result
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/profiles", tags=["Utilities"])
async def list_available_profiles():
    """List all available profile URLs for testing"""
    return {
        "available_profiles": list(url_mapping.keys()),
        "count": len(url_mapping)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)