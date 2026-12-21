from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

LOGREG_PATH = Path("models/logreg_baseline.joblib")
MLP_PATH = Path("models/simple_mlp.pt")
MLP_SCALER_PATH = Path("models/mlp_scaler.joblib")
CLASS_NAMES = ["class_0", "class_1", "class_2"]


class SimpleMLP(nn.Module):
    def __init__(self, in_features: int = 13, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


ml_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for path in (LOGREG_PATH, MLP_PATH, MLP_SCALER_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found at {path}")

    ml_models["wine"] = joblib.load(LOGREG_PATH)

    mlp = SimpleMLP()
    mlp.load_state_dict(torch.load(MLP_PATH, map_location="cpu", weights_only=True))
    mlp.eval()
    ml_models["mlp"] = mlp
    ml_models["mlp_scaler"] = joblib.load(MLP_SCALER_PATH)

    yield
    ml_models.clear()


app = FastAPI(title="Wine Classifier API", lifespan=lifespan)


class WineFeatures(BaseModel):
    features: Annotated[
        list[float],
        Field(min_length=13, max_length=13, description="13 numeric wine features in training order"),
    ]


class PredictionResponse(BaseModel):
    predicted_class: str
    class_id: int
    confidence: float | None = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "wine" in ml_models,
        "mlp_loaded": "mlp" in ml_models and "mlp_scaler" in ml_models,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: WineFeatures):
    model = ml_models.get("wine")
    if model is None:
        raise HTTPException(status_code=503, detail="Baseline model not loaded")

    X = np.array([payload.features], dtype=float)
    class_id = int(model.predict(X)[0])

    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(X)[0]))

    return PredictionResponse(
        predicted_class=CLASS_NAMES[class_id],
        class_id=class_id,
        confidence=confidence,
    )


@app.post("/predict/mlp", response_model=PredictionResponse)
def predict_mlp(payload: WineFeatures):
    mlp = ml_models.get("mlp")
    scaler = ml_models.get("mlp_scaler")
    if mlp is None or scaler is None:
        raise HTTPException(status_code=503, detail="MLP model or scaler not loaded")

    X = np.array([payload.features], dtype=float)
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.inference_mode():
        logits = mlp(X_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        class_id = int(probs.argmax().item())
        confidence = float(probs[class_id].item())

    return PredictionResponse(
        predicted_class=CLASS_NAMES[class_id],
        class_id=class_id,
        confidence=confidence,
    )