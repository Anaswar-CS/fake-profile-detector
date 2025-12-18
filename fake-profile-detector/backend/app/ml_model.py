"""
Machine Learning model wrapper for profile detection
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.feature_extractor import FeatureExtractor


class ProfileDetectorModel:
    """Wrapper for the fake profile detection model"""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.model = None
        self.feature_extractor = FeatureExtractor()
        self.feature_names = None
        
    def load_model(self):
        """Load trained model from disk"""
        model_path = os.path.join(self.model_dir, "model.pkl")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
        
        self.model = joblib.load(model_path)
        print(f"✓ Model loaded from {model_path}")
        
        # Load feature names if available
        feature_names_path = os.path.join(self.model_dir, "feature_names.pkl")
        if os.path.exists(feature_names_path):
            self.feature_names = joblib.load(feature_names_path)
    
    def predict(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make prediction for a single profile
        
        Args:
            profile_data: Dictionary with profile information
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Extract features
        features = self.feature_extractor.extract_profile_features(profile_data)
        
        # Create DataFrame for prediction
        feature_list = self.feature_extractor.get_feature_names()
        X = pd.DataFrame([{k: features[k] for k in feature_list}])
        X['combined_text'] = features['combined_text']
        
        # Get prediction and probability
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Get feature importance
        explanation = self._explain_prediction(X, prediction, probabilities)
        
        return {
            'label': 'fake' if prediction == 1 else 'real',
            'confidence': float(max(probabilities)),
            'probabilities': {
                'real': float(probabilities[0]),
                'fake': float(probabilities[1])
            },
            'explanation': explanation,
            'details': {
                'prediction_value': int(prediction),
                'features_extracted': len(feature_list),
                'model_type': 'LogisticRegression'
            }
        }
    
    def _explain_prediction(self, X: pd.DataFrame, prediction: int, probabilities: np.ndarray) -> Dict[str, List[Dict[str, Any]]]:
        """Generate explanation for prediction"""
        
        # Get feature coefficients from the logistic regression model
        try:
            # Access the logistic regression from the pipeline
            lr_model = self.model.named_steps['classifier']
            coefficients = lr_model.coef_[0]
            
            # Get transformed features
            preprocessor = self.model.named_steps['preprocessor']
            X_transformed = preprocessor.transform(X)
            
            # Calculate feature contributions
            if hasattr(X_transformed, 'toarray'):
                X_transformed = X_transformed.toarray()
            
            contributions = X_transformed[0] * coefficients
            
            # Get feature names from the preprocessor
            feature_names = []
            
            # TF-IDF features
            if hasattr(preprocessor.named_transformers_['text'], 'get_feature_names_out'):
                tfidf_features = preprocessor.named_transformers_['text'].get_feature_names_out()
                feature_names.extend(tfidf_features)
            
            # Numeric features
            numeric_transformer = preprocessor.named_transformers_['numeric']
            if isinstance(numeric_transformer, Pipeline):
                numeric_features = preprocessor.transformers_[1][2]
            else:
                numeric_features = preprocessor.transformers_[1][2]
            feature_names.extend(numeric_features)
            
            # Sort by absolute contribution
            feature_contributions = list(zip(feature_names[:len(contributions)], contributions))
            feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Top positive (fake indicators) and negative (real indicators)
            top_positive = [
                {'feature': name, 'contribution': float(contrib)}
                for name, contrib in feature_contributions if contrib > 0
            ][:5]
            
            top_negative = [
                {'feature': name, 'contribution': float(contrib)}
                for name, contrib in feature_contributions if contrib < 0
            ][:5]
            
        except Exception as e:
            print(f"Warning: Could not extract feature importance: {e}")
            top_positive = []
            top_negative = []
        
        # Add simplified explanations
        simplified_explanation = []
        
        if prediction == 1:  # Fake
            if probabilities[1] > 0.8:
                simplified_explanation.append("High confidence fake profile indicators detected")
            if X['bio_emoji_count'].values[0] > 5:
                simplified_explanation.append("Excessive emoji usage in bio")
            if X['bio_exclamation_count'].values[0] > 3:
                simplified_explanation.append("Multiple exclamation marks suggest spam")
            if X['follower_following_ratio'].values[0] < 0.5:
                simplified_explanation.append("Following more accounts than followers (suspicious)")
            if X['engagement_rate'].values[0] < 0.01:
                simplified_explanation.append("Very low engagement rate")
            if X['account_age_days'].values[0] < 100:
                simplified_explanation.append("New account (less than 100 days old)")
        else:  # Real
            if probabilities[0] > 0.8:
                simplified_explanation.append("Strong legitimate profile indicators")
            if X['verified'].values[0] == 1:
                simplified_explanation.append("Verified account")
            if X['engagement_rate'].values[0] > 0.03:
                simplified_explanation.append("Healthy engagement rate")
            if X['follower_following_ratio'].values[0] > 2:
                simplified_explanation.append("Good follower to following ratio")
            if X['account_age_days'].values[0] > 365:
                simplified_explanation.append("Established account (over 1 year old)")
        
        return {
            'top_fake_indicators': top_positive,
            'top_real_indicators': top_negative,
            'summary': simplified_explanation
        }