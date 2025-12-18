"""
Feature extraction module for social media profiles
"""
import re
from typing import Dict, Any
import numpy as np


class FeatureExtractor:
    """Extract features from social media profile data"""
    
    @staticmethod
    def extract_text_features(text: str) -> Dict[str, float]:
        """Extract features from text (bio or posts)"""
        if not text or not isinstance(text, str):
            text = ""
        
        text_lower = text.lower()
        
        features = {
            # Spam indicators
            'emoji_count': len(re.findall(r'[😀-🙏🌀-🗿🚀-🛿]', text)),
            'exclamation_count': text.count('!'),
            'caps_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'url_count': len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)),
            
            # Spam keywords
            'free_keyword': int('free' in text_lower),
            'click_keyword': int('click' in text_lower),
            'follow_keyword': int('follow' in text_lower),
            'dm_keyword': int('dm' in text_lower or 'direct message' in text_lower),
            'money_keyword': int(any(word in text_lower for word in ['money', 'cash', '$$$', 'earn', 'profit'])),
            'crypto_keyword': int(any(word in text_lower for word in ['crypto', 'bitcoin', 'trading', 'forex'])),
            
            # Legitimacy indicators
            'text_length': len(text),
            'word_count': len(text.split()),
            'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
        }
        
        return features
    
    @staticmethod
    def extract_profile_features(profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract all features from profile data"""
        
        # Extract text features
        bio_features = FeatureExtractor.extract_text_features(profile_data.get('bio', ''))
        bio_features = {f'bio_{k}': v for k, v in bio_features.items()}
        
        posts_text = profile_data.get('recent_posts', '')
        posts_features = FeatureExtractor.extract_text_features(posts_text)
        posts_features = {f'posts_{k}': v for k, v in posts_features.items()}
        
        # Numeric features
        followers = profile_data.get('followers', 0)
        following = profile_data.get('following', 0)
        
        numeric_features = {
            'followers': followers,
            'following': following,
            'posts_count': profile_data.get('posts_count', 0),
            'account_age_days': profile_data.get('account_age_days', 0),
            'engagement_rate': profile_data.get('engagement_rate', 0.0),
            'verified': int(profile_data.get('verified', 0)),
            'follower_following_ratio': followers / max(following, 1),
            'posts_per_day': profile_data.get('posts_count', 0) / max(profile_data.get('account_age_days', 1), 1),
        }
        
        # Combine all features
        all_features = {
            **bio_features,
            **posts_features,
            **numeric_features,
            'combined_text': f"{profile_data.get('bio', '')} {profile_data.get('recent_posts', '')}"
        }
        
        return all_features
    
    @staticmethod
    def get_feature_names() -> list:
        """Get list of all feature names"""
        return [
            # Bio text features
            'bio_emoji_count', 'bio_exclamation_count', 'bio_caps_ratio', 'bio_url_count',
            'bio_free_keyword', 'bio_click_keyword', 'bio_follow_keyword', 'bio_dm_keyword',
            'bio_money_keyword', 'bio_crypto_keyword', 'bio_text_length', 'bio_word_count',
            'bio_avg_word_length',
            
            # Posts text features
            'posts_emoji_count', 'posts_exclamation_count', 'posts_caps_ratio', 'posts_url_count',
            'posts_free_keyword', 'posts_click_keyword', 'posts_follow_keyword', 'posts_dm_keyword',
            'posts_money_keyword', 'posts_crypto_keyword', 'posts_text_length', 'posts_word_count',
            'posts_avg_word_length',
            
            # Numeric features
            'followers', 'following', 'posts_count', 'account_age_days', 'engagement_rate',
            'verified', 'follower_following_ratio', 'posts_per_day',
        ]