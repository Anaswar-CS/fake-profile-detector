# 🛡️ Fake Social Media Profile Detector

Detects fake and bot accounts using machine learning with **95%+ accuracy** and real-time explainable predictions.

## Tech Stack
- **Frontend** — React + TypeScript + Tailwind CSS
- **Backend** — FastAPI + Python
- **ML** — Logistic Regression + TF-IDF Vectorization
- **Features** — 30+ signals: text patterns, engagement metrics, account behavior

## Getting Started

**Backend**
```bash
cd backend
pip install -r requirements.txt
python model/train.py
uvicorn main:app --reload
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

## API

`POST /predict` — takes profile data, returns a classification with confidence score and top contributing features.

```json
{
  "prediction": "fake",
  "confidence": 0.94,
  "top_features": ["following_to_followers_ratio", "low_engagement", "account_age"]
}
```

## License
MIT
