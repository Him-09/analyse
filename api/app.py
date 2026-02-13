"""
FastAPI backend — serves predictions and the React frontend.
Run:  uvicorn api.app:app --reload
or:   python api/app.py
Open: http://127.0.0.1:8000
Docs: http://127.0.0.1:8000/docs
"""

import json
import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── paths ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "model.joblib")
META_PATH = os.path.join(PROJECT_DIR, "models", "metadata.json")
FRONTEND_DIR = os.path.join(PROJECT_DIR, "frontend", "dist")

# ── shared state ──
model = None
metadata = None


def load_model():
    global model, metadata
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  Model not found at {MODEL_PATH}. Train it first with src/train_model.py")
        return
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"✔ Model loaded ({META_PATH})")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Product Performance Predictor",
    description="KNN model — predict whether a product is performant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ──
class PredictRequest(BaseModel):
    price: float = Field(..., ge=0, example=499.99)
    num_reviews: int = Field(..., ge=0, example=42)
    discount: int = Field(0, ge=0, le=100, example=15)
    category: str = Field(..., example="Laptops")


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probabilities: dict
    input: dict


# ── API routes ──
@app.post("/api/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    row = {
        "price": body.price,
        "num_reviews": body.num_reviews,
        "discount": body.discount,
        "log_price": float(np.log1p(body.price)),
        "log_num_reviews": float(np.log1p(body.num_reviews)),
        "desc_length": 0,  # Not available at inference time
        "has_discount": 1 if body.discount > 0 else 0,
        "price_savings": body.price * body.discount / (100 - body.discount) if body.discount > 0 and body.discount < 100 else 0,
        "price_per_review": body.price / body.num_reviews if body.num_reviews > 0 else body.price,
        "review_density": 1.0,  # Neutral default (no category median at inference)
        "price_rank": 0.5,      # Neutral default (median percentile)
        "popularity_score": 0.0,  # Not available at inference (rating unknown)
        "is_budget": 0,
        "is_premium": 0,
        "category": body.category,
    }
    X = pd.DataFrame([row])

    prediction = int(model.predict(X)[0])
    probas = model.predict_proba(X)[0].tolist() if hasattr(model, "predict_proba") else []

    return {
        "prediction": prediction,
        "label": "Performant ✅" if prediction == 1 else "Non performant ❌",
        "probabilities": {
            "non_performant": round(probas[0], 4) if probas else None,
            "performant": round(probas[1], 4) if probas else None,
        },
        "input": {"price": body.price, "num_reviews": body.num_reviews, "discount": body.discount, "category": body.category},
    }


@app.get("/api/categories")
def categories():
    if metadata is None:
        return {"categories": []}
    return {"categories": metadata.get("categories", [])}


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


# ── Serve React frontend (SPA fallback) ──
if os.path.isdir(FRONTEND_DIR):
    @app.get("/")
    async def root():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


# ── Main ──
if __name__ == "__main__":
    import uvicorn

    print("\n🚀 Starting FastAPI server at http://127.0.0.1:8000")
    print("   POST /api/predict     — predict product performance")
    print("   GET  /api/categories  — list available categories")
    print("   GET  /api/docs        — interactive Swagger docs")
    print("   GET  /                — React frontend\n")
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
