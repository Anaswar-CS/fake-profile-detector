"""
Train the fake profile detection model
"""
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from app.feature_extractor import FeatureExtractor


def load_and_prepare_data(csv_path: str = "data/profiles.csv"):
    """Load and prepare training data"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"✓ Loaded {len(df)} profiles ({df['label'].sum()} fake, {len(df) - df['label'].sum()} real)")
    
    # Extract features for all profiles
    extractor = FeatureExtractor()
    
    features_list = []
    for _, row in df.iterrows():
        profile_dict = row.to_dict()
        features = extractor.extract_profile_features(profile_dict)
        features_list.append(features)
    
    # Create feature DataFrame
    feature_names = extractor.get_feature_names()
    X = pd.DataFrame([{k: f[k] for k in feature_names} for f in features_list])
    X['combined_text'] = [f['combined_text'] for f in features_list]
    
    y = df['label'].values
    
    print(f"✓ Extracted {len(feature_names)} features + text features")
    
    return X, y, feature_names


def build_pipeline(feature_names):
    """Build ML pipeline with preprocessing and model"""
    
    # Define numeric features (all except combined_text)
    numeric_features = feature_names
    
    # Create preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(max_features=100, ngram_range=(1, 2)), 'combined_text'),
            ('numeric', StandardScaler(), numeric_features)
        ]
    )
    
    # Create full pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced'
        ))
    ])
    
    return pipeline


def train_model():
    """Main training function"""
    print("\n" + "="*60)
    print("FAKE SOCIAL MEDIA PROFILE DETECTOR - MODEL TRAINING")
    print("="*60 + "\n")
    
    # Load data
    X, y, feature_names = load_and_prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples\n")
    
    # Build and train pipeline
    print("Building ML pipeline...")
    pipeline = build_pipeline(feature_names)
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("✓ Model trained successfully!\n")
    
    # Evaluate
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60 + "\n")
    
    # Training metrics
    y_train_pred = pipeline.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    print(f"Training Accuracy: {train_acc:.4f}")
    
    # Test metrics
    y_test_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred)
    recall = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1 Score:       {f1:.4f}\n")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print("Confusion Matrix:")
    print(f"                Predicted")
    print(f"              Real  Fake")
    print(f"Actual Real   {cm[0][0]:4d}  {cm[0][1]:4d}")
    print(f"       Fake   {cm[1][0]:4d}  {cm[1][1]:4d}\n")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.pkl"
    
    print(f"Saving model to {model_path}...")
    joblib.dump(pipeline, model_path)
    
    # Save feature names
    feature_names_path = "models/feature_names.pkl"
    joblib.dump(feature_names, feature_names_path)
    
    print(f"✓ Model saved successfully!\n")
    print("="*60)
    print("TRAINING COMPLETE")
    print("="*60 + "\n")
    
    return pipeline


if __name__ == "__main__":
    train_model()