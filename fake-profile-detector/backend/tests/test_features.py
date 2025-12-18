"""
Unit tests for feature extraction
"""
import pytest
from app.feature_extractor import FeatureExtractor


def test_text_features_basic():
    """Test basic text feature extraction"""
    extractor = FeatureExtractor()
    
    text = "Hello! Check this out! 🔥🔥 Click here for FREE money!"
    features = extractor.extract_text_features(text)
    
    assert features['emoji_count'] == 2
    assert features['exclamation_count'] == 3
    assert features['free_keyword'] == 1
    assert features['click_keyword'] == 1
    assert features['money_keyword'] == 1
    assert features['text_length'] == len(text)


def test_text_features_empty():
    """Test feature extraction with empty text"""
    extractor = FeatureExtractor()
    
    features = extractor.extract_text_features("")
    
    assert features['emoji_count'] == 0
    assert features['text_length'] == 0
    assert features['word_count'] == 0


def test_text_features_spam_keywords():
    """Test spam keyword detection"""
    extractor = FeatureExtractor()
    
    spam_text = "Follow me! DM for crypto trading. Click link for Bitcoin profits!"
    features = extractor.extract_text_features(spam_text)
    
    assert features['follow_keyword'] == 1
    assert features['dm_keyword'] == 1
    assert features['crypto_keyword'] == 1
    assert features['click_keyword'] == 1


def test_profile_features_real():
    """Test feature extraction for real profile"""
    extractor = FeatureExtractor()
    
    profile = {
        'username': 'john_doe',
        'bio': 'Software engineer. Love hiking.',
        'recent_posts': 'Great hike today! | Working on new project',
        'followers': 1000,
        'following': 500,
        'posts_count': 250,
        'account_age_days': 730,
        'engagement_rate': 0.05,
        'verified': 1
    }
    
    features = extractor.extract_profile_features(profile)
    
    assert 'bio_text_length' in features
    assert 'posts_emoji_count' in features
    assert features['followers'] == 1000
    assert features['follower_following_ratio'] == 2.0
    assert features['verified'] == 1


def test_profile_features_fake():
    """Test feature extraction for fake profile"""
    extractor = FeatureExtractor()
    
    profile = {
        'username': 'spam_bot',
        'bio': '🔥 FREE followers! Click here! 💰💰💰',
        'recent_posts': 'GET RICH QUICK! Follow now! DM me!',
        'followers': 50000,
        'following': 80000,
        'posts_count': 50,
        'account_age_days': 30,
        'engagement_rate': 0.001,
        'verified': 0
    }
    
    features = extractor.extract_profile_features(profile)
    
    assert features['bio_emoji_count'] > 0
    assert features['bio_free_keyword'] == 1
    assert features['bio_click_keyword'] == 1
    assert features['posts_money_keyword'] == 1
    assert features['follower_following_ratio'] < 1
    assert features['engagement_rate'] < 0.01


def test_feature_names():
    """Test that feature names are returned correctly"""
    extractor = FeatureExtractor()
    feature_names = extractor.get_feature_names()
    
    assert len(feature_names) > 0
    assert 'followers' in feature_names
    assert 'engagement_rate' in feature_names
    assert 'bio_emoji_count' in feature_names


def test_follower_ratio_calculation():
    """Test follower/following ratio calculation"""
    extractor = FeatureExtractor()
    
    # High ratio (legitimate)
    profile1 = {
        'followers': 10000,
        'following': 500,
        'posts_count': 100,
        'account_age_days': 365,
        'engagement_rate': 0.05,
        'verified': 1,
        'bio': 'Test',
        'recent_posts': 'Test'
    }
    features1 = extractor.extract_profile_features(profile1)
    assert features1['follower_following_ratio'] == 20.0
    
    # Low ratio (suspicious)
    profile2 = {
        'followers': 500,
        'following': 10000,
        'posts_count': 100,
        'account_age_days': 365,
        'engagement_rate': 0.05,
        'verified': 0,
        'bio': 'Test',
        'recent_posts': 'Test'
    }
    features2 = extractor.extract_profile_features(profile2)
    assert features2['follower_following_ratio'] == 0.05