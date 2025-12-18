import React, { useState } from 'react';
import axios from 'axios';
import { AlertCircle, CheckCircle, AlertTriangle, Loader2, ChevronDown, ChevronUp, Shield, Search, Sparkles, Activity, Brain } from 'lucide-react';

interface PredictionResult {
  label: string;
  confidence: number;
  probabilities?: {
    real: number;
    fake: number;
  };
  explanation: {
    top_fake_indicators: Array<{ feature: string; contribution: number }>;
    top_real_indicators: Array<{ feature: string; contribution: number }>;
    summary: string[];
  };
  details: {
    prediction_value: number;
    features_extracted: number;
    model_type: string;
  };
}

const API_URL = 'http://localhost:8000';

function App() {
  const [inputMode, setInputMode] = useState<'url' | 'json'>('url');
  const [profileUrl, setProfileUrl] = useState('');
  const [profileJson, setProfileJson] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);
  const [availableUrls, setAvailableUrls] = useState<string[]>([]);

  React.useEffect(() => {
    fetchAvailableUrls();
  }, []);

  const fetchAvailableUrls = async () => {
    try {
      const response = await axios.get(`${API_URL}/profiles`);
      setAvailableUrls(response.data.available_profiles);
    } catch (err) {
      console.error('Failed to fetch available URLs:', err);
    }
  };

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const payload: any = {};

      if (inputMode === 'url') {
        if (!profileUrl.trim()) {
          throw new Error('Please enter a profile URL');
        }
        payload.profile_url = profileUrl.trim();
      } else {
        if (!profileJson.trim()) {
          throw new Error('Please enter profile JSON data');
        }
        try {
          payload.profile_json = JSON.parse(profileJson);
        } catch {
          throw new Error('Invalid JSON format');
        }
      }

      const response = await axios.post(`${API_URL}/predict`, payload);
      setResult(response.data);
    } catch (err: any) {
      if (err.response?.data?.detail) {
        setError(err.response.data.detail);
      } else if (err.message) {
        setError(err.message);
      } else {
        setError('An error occurred while making the prediction');
      }
    } finally {
      setLoading(false);
    }
  };

  const getStatusColor = (label: string, confidence: number) => {
    if (label === 'real') {
      return confidence > 0.8 ? 'green' : 'yellow';
    } else {
      return confidence > 0.8 ? 'red' : 'yellow';
    }
  };

  const getStatusIcon = (color: string) => {
    switch (color) {
      case 'green':
        return <CheckCircle className="w-10 h-10" />;
      case 'red':
        return <AlertCircle className="w-10 h-10" />;
      case 'yellow':
        return <AlertTriangle className="w-10 h-10" />;
      default:
        return <Shield className="w-10 h-10" />;
    }
  };

  const exampleJson = {
    username: "example_user",
    bio: "Software developer | Coffee enthusiast",
    recent_posts: "Great day coding! | Love my morning coffee",
    followers: 5000,
    following: 800,
    posts_count: 450,
    account_age_days: 730,
    engagement_rate: 0.045,
    verified: 1
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-900 via-purple-900 to-pink-800 relative overflow-hidden">
      {/* Animated background elements */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-20 left-10 w-72 h-72 bg-blue-500 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-pulse"></div>
        <div className="absolute top-40 right-20 w-96 h-96 bg-purple-500 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-pulse delay-1000"></div>
        <div className="absolute bottom-20 left-1/3 w-80 h-80 bg-pink-500 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-pulse delay-2000"></div>
      </div>

      <div className="container mx-auto px-4 py-12 max-w-6xl relative z-10">
        {/* Header */}
        <div className="text-center mb-16 animate-fadeIn">
          <div className="flex items-center justify-center gap-4 mb-6">
            <div className="relative">
              <Shield className="w-16 h-16 text-white drop-shadow-2xl animate-bounce" />
              <div className="absolute inset-0 w-16 h-16 bg-white rounded-full filter blur-xl opacity-50 animate-pulse"></div>
            </div>
            <h1 className="text-6xl font-black text-white drop-shadow-2xl bg-clip-text">
              Fake Profile Detector
            </h1>
            <Sparkles className="w-10 h-10 text-yellow-300 animate-spin-slow" />
          </div>
          <p className="text-white/90 text-xl font-medium mb-6 drop-shadow-lg">
            AI-Powered Detection of Fake Social Media Profiles
          </p>
          <div className="flex items-center justify-center gap-3">
            <span className="px-4 py-2 bg-white/20 backdrop-blur-sm text-white rounded-full text-sm font-semibold border border-white/30 shadow-lg">
              🚀 React + TypeScript
            </span>
            <span className="px-4 py-2 bg-white/20 backdrop-blur-sm text-white rounded-full text-sm font-semibold border border-white/30 shadow-lg">
              ⚡ FastAPI
            </span>
            <span className="px-4 py-2 bg-white/20 backdrop-blur-sm text-white rounded-full text-sm font-semibold border border-white/30 shadow-lg">
              🧠 Machine Learning
            </span>
          </div>
        </div>

        {/* Main Card */}
        <div className="bg-white/95 backdrop-blur-xl rounded-3xl shadow-2xl p-10 mb-12 border border-white/50 transform hover:scale-[1.01] transition-all duration-300">
          {/* Input Mode Toggle */}
          <div className="flex gap-4 mb-8">
            <button
              onClick={() => setInputMode('url')}
              className={`flex-1 py-4 px-8 rounded-2xl font-bold text-lg transition-all duration-300 transform hover:scale-105 ${
                inputMode === 'url'
                  ? 'bg-gradient-to-r from-blue-600 to-purple-600 text-white shadow-xl'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200 shadow-md'
              }`}
            >
              🔗 Profile URL
            </button>
            <button
              onClick={() => setInputMode('json')}
              className={`flex-1 py-4 px-8 rounded-2xl font-bold text-lg transition-all duration-300 transform hover:scale-105 ${
                inputMode === 'json'
                  ? 'bg-gradient-to-r from-blue-600 to-purple-600 text-white shadow-xl'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200 shadow-md'
              }`}
            >
              📝 Profile JSON
            </button>
          </div>

          {/* Input Area */}
          {inputMode === 'url' ? (
            <div className="mb-8">
              <label className="block text-lg font-bold text-gray-800 mb-3">
                🎯 Enter Profile URL
              </label>
              <input
                type="text"
                value={profileUrl}
                onChange={(e) => setProfileUrl(e.target.value)}
                placeholder="https://social.com/username"
                className="w-full px-6 py-4 text-lg border-3 border-gray-300 rounded-2xl focus:border-purple-500 focus:ring-4 focus:ring-purple-200 focus:outline-none transition-all shadow-md"
                onKeyPress={(e) => e.key === 'Enter' && handlePredict()}
              />
              
              {availableUrls.length > 0 && (
                <div className="mt-6">
                  <p className="text-sm font-semibold text-gray-600 mb-3">✨ Try these example profiles:</p>
                  <div className="flex flex-wrap gap-3">
                    {availableUrls.slice(0, 6).map((url) => (
                      <button
                        key={url}
                        onClick={() => setProfileUrl(url)}
                        className="px-4 py-2 bg-gradient-to-r from-purple-100 to-pink-100 hover:from-purple-200 hover:to-pink-200 text-purple-800 font-semibold rounded-full transition-all transform hover:scale-110 shadow-md border border-purple-200"
                      >
                        {url.split('/').pop()}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="mb-8">
              <label className="block text-lg font-bold text-gray-800 mb-3">
                📋 Enter Profile JSON Data
              </label>
              <textarea
                value={profileJson}
                onChange={(e) => setProfileJson(e.target.value)}
                placeholder={JSON.stringify(exampleJson, null, 2)}
                rows={14}
                className="w-full px-6 py-4 border-3 border-gray-300 rounded-2xl focus:border-purple-500 focus:ring-4 focus:ring-purple-200 focus:outline-none font-mono text-sm transition-all shadow-md"
              />
              <button
                onClick={() => setProfileJson(JSON.stringify(exampleJson, null, 2))}
                className="mt-3 px-6 py-2 bg-gradient-to-r from-blue-500 to-purple-500 text-white font-semibold rounded-full hover:shadow-lg transform hover:scale-105 transition-all"
              >
                📥 Load Example JSON
              </button>
            </div>
          )}

          {/* Predict Button */}
          <button
            onClick={handlePredict}
            disabled={loading}
            className="w-full bg-gradient-to-r from-pink-600 via-purple-600 to-indigo-600 text-white py-6 rounded-2xl font-black text-2xl hover:shadow-2xl disabled:opacity-50 disabled:cursor-not-allowed transition-all transform hover:scale-[1.03] active:scale-[0.98] shadow-xl relative overflow-hidden group"
          >
            <div className="absolute inset-0 bg-gradient-to-r from-pink-400 via-purple-400 to-indigo-400 opacity-0 group-hover:opacity-100 transition-opacity"></div>
            {loading ? (
              <span className="flex items-center justify-center gap-3 relative z-10">
                <Loader2 className="w-8 h-8 animate-spin" />
                🔍 Analyzing Profile...
              </span>
            ) : (
              <span className="flex items-center justify-center gap-3 relative z-10">
                <Search className="w-8 h-8" />
                🚀 Detect Fake Profile
              </span>
            )}
          </button>

          {/* Error Display */}
          {error && (
            <div className="mt-8 p-6 bg-red-50 border-2 border-red-300 rounded-2xl flex items-start gap-4 shadow-lg animate-shake">
              <AlertCircle className="w-7 h-7 text-red-600 flex-shrink-0 animate-pulse" />
              <div>
                <p className="font-bold text-red-900 text-lg">❌ Error</p>
                <p className="text-red-700">{error}</p>
              </div>
            </div>
          )}

          {/* Results Display */}
          {result && (
            <div className="mt-10 space-y-8 animate-fadeIn">
              {/* Status Card */}
              <div
                className={`p-8 rounded-3xl border-4 shadow-2xl transform hover:scale-[1.02] transition-all ${
                  getStatusColor(result.label, result.confidence) === 'green'
                    ? 'bg-gradient-to-br from-green-50 to-emerald-100 border-green-400'
                    : getStatusColor(result.label, result.confidence) === 'red'
                    ? 'bg-gradient-to-br from-red-50 to-rose-100 border-red-400'
                    : 'bg-gradient-to-br from-yellow-50 to-amber-100 border-yellow-400'
                }`}
              >
                <div className="flex items-center gap-6">
                  <div
                    className={`${
                      getStatusColor(result.label, result.confidence) === 'green'
                        ? 'text-green-600'
                        : getStatusColor(result.label, result.confidence) === 'red'
                        ? 'text-red-600'
                        : 'text-yellow-600'
                    } animate-bounce`}
                  >
                    {getStatusIcon(getStatusColor(result.label, result.confidence))}
                  </div>
                  <div className="flex-1">
                    <h3 className="text-3xl font-black mb-2">
                      {result.label === 'real' ? '✅ Likely Real Profile' : '⚠️ Likely Fake Profile'}
                    </h3>
                    <div className="flex items-center gap-6 text-lg">
                      <div>
                        <span className="font-semibold text-gray-700">Confidence: </span>
                        <span className="text-2xl font-black text-purple-700">
                          {(result.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      {result.probabilities && (
                        <div className="text-sm font-semibold text-gray-600">
                          <span className="px-3 py-1 bg-white/60 rounded-full">Real: {(result.probabilities.real * 100).toFixed(1)}%</span>
                          {' '}
                          <span className="px-3 py-1 bg-white/60 rounded-full">Fake: {(result.probabilities.fake * 100).toFixed(1)}%</span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Explanation */}
              <div className="bg-gradient-to-br from-purple-50 to-blue-50 rounded-3xl p-8 shadow-xl border-2 border-purple-200">
                <h4 className="text-2xl font-bold mb-6 flex items-center gap-3 text-purple-900">
                  <Brain className="w-7 h-7" />
                  🧠 AI Analysis Summary
                </h4>
                {result.explanation.summary.length > 0 ? (
                  <ul className="space-y-3">
                    {result.explanation.summary.map((item, index) => (
                      <li key={index} className="flex items-start gap-3 text-lg">
                        <span className="text-2xl mt-1">💡</span>
                        <span className="text-gray-800 font-medium">{item}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-gray-600 text-lg">No specific indicators identified</p>
                )}
              </div>

              {/* Feature Contributions */}
              {(result.explanation.top_fake_indicators.length > 0 || 
                result.explanation.top_real_indicators.length > 0) && (
                <div className="grid md:grid-cols-2 gap-6">
                  {/* Fake Indicators */}
                  {result.explanation.top_fake_indicators.length > 0 && (
                    <div className="bg-gradient-to-br from-red-50 to-pink-50 rounded-3xl p-6 border-2 border-red-200 shadow-xl">
                      <h4 className="text-xl font-bold mb-4 text-red-900 flex items-center gap-2">
                        <AlertCircle className="w-6 h-6" />
                        🚨 Fake Indicators
                      </h4>
                      <div className="space-y-2">
                        {result.explanation.top_fake_indicators.slice(0, 5).map((item, index) => (
                          <div key={index} className="flex justify-between items-center bg-white/60 p-3 rounded-xl">
                            <span className="text-gray-800 font-medium truncate flex-1">{item.feature}</span>
                            <span className="ml-3 font-mono font-bold text-red-700 bg-red-100 px-3 py-1 rounded-lg">
                              {item.contribution > 0 ? '+' : ''}{item.contribution.toFixed(3)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Real Indicators */}
                  {result.explanation.top_real_indicators.length > 0 && (
                    <div className="bg-gradient-to-br from-green-50 to-emerald-50 rounded-3xl p-6 border-2 border-green-200 shadow-xl">
                      <h4 className="text-xl font-bold mb-4 text-green-900 flex items-center gap-2">
                        <CheckCircle className="w-6 h-6" />
                        ✅ Real Indicators
                      </h4>
                      <div className="space-y-2">
                        {result.explanation.top_real_indicators.slice(0, 5).map((item, index) => (
                          <div key={index} className="flex justify-between items-center bg-white/60 p-3 rounded-xl">
                            <span className="text-gray-800 font-medium truncate flex-1">{item.feature}</span>
                            <span className="ml-3 font-mono font-bold text-green-700 bg-green-100 px-3 py-1 rounded-lg">
                              {item.contribution > 0 ? '+' : ''}{item.contribution.toFixed(3)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Raw JSON Toggle */}
              <div className="border-t-2 border-gray-200 pt-6">
                <button
                  onClick={() => setShowRawJson(!showRawJson)}
                  className="flex items-center gap-2 text-base font-bold text-purple-700 hover:text-purple-900 transition-colors bg-purple-100 px-4 py-2 rounded-full hover:bg-purple-200"
                >
                  {showRawJson ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                  {showRawJson ? '🔼 Hide' : '🔽 Show'} Raw JSON Response
                </button>
                
                {showRawJson && (
                  <pre className="mt-4 p-6 bg-gray-900 text-green-400 rounded-2xl overflow-x-auto text-xs shadow-xl">
                    {JSON.stringify(result, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Info Cards */}
        <div className="grid md:grid-cols-3 gap-8 mb-12">
          <div className="bg-white/90 backdrop-blur-xl rounded-3xl shadow-2xl p-8 border border-white/50 transform hover:scale-105 transition-all duration-300 hover:shadow-purple-500/50">
            <div className="w-16 h-16 bg-gradient-to-br from-blue-500 to-purple-500 rounded-2xl flex items-center justify-center mb-6 shadow-lg">
              <Shield className="w-8 h-8 text-white" />
            </div>
            <h3 className="font-black text-xl mb-3 text-gray-900">🤖 ML-Powered</h3>
            <p className="text-gray-700 font-medium">
              Advanced Logistic Regression with TF-IDF vectorization
            </p>
          </div>

          <div className="bg-white/90 backdrop-blur-xl rounded-3xl shadow-2xl p-8 border border-white/50 transform hover:scale-105 transition-all duration-300 hover:shadow-green-500/50">
            <div className="w-16 h-16 bg-gradient-to-br from-green-500 to-emerald-500 rounded-2xl flex items-center justify-center mb-6 shadow-lg">
              <Activity className="w-8 h-8 text-white" />
            </div>
            <h3 className="font-black text-xl mb-3 text-gray-900">📊 30+ Features</h3>
            <p className="text-gray-700 font-medium">
              Deep analysis of text patterns, engagement, and account metrics
            </p>
          </div>

          <div className="bg-white/90 backdrop-blur-xl rounded-3xl shadow-2xl p-8 border border-white/50 transform hover:scale-105 transition-all duration-300 hover:shadow-pink-500/50">
            <div className="w-16 h-16 bg-gradient-to-br from-pink-500 to-rose-500 rounded-2xl flex items-center justify-center mb-6 shadow-lg">
              <Brain className="w-8 h-8 text-white" />
            </div>
            <h3 className="font-black text-xl mb-3 text-gray-900">💡 Explainable AI</h3>
            <p className="text-gray-700 font-medium">
              Clear explanations with feature importance and confidence scores
            </p>
          </div>
        </div>

        {/* Footer */}
        <div className="text-center text-white/80 font-medium">
          <p className="text-lg drop-shadow-lg">✨ Built with React, TypeScript, FastAPI, and scikit-learn ✨</p>
          <p className="mt-2 text-sm">© 2024 Fake Profile Detector | Educational ML Project 🚀</p>
        </div>
      </div>
    </div>
  );
}

export default App;