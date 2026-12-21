from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "mlp_loaded": True,
    }


def test_predict_valid_wine():
    payload = {
        "features": [
            14.23, 1.71, 2.43, 15.6, 127.0, 2.8,
            3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0,
        ]
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == "class_0"
    assert data["class_id"] == 0
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_mlp_valid_wine():
    payload = {
        "features": [
            14.23, 1.71, 2.43, 15.6, 127.0, 2.8,
            3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0,
        ]
    }
    with TestClient(app) as client:
        response = client.post("/predict/mlp", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == "class_0"
    assert data["class_id"] == 0
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_rejects_wrong_feature_count():
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert response.status_code == 422