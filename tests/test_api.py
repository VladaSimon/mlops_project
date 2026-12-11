import pickle
from fastapi.testclient import TestClient
from src.app import app


def test_predict(trained_pipeline, sample_data, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as file:
        pickle.dump(trained_pipeline, file)

    monkeypatch.setattr("src.app.MODEL_PATH", model_path)

    sample = sample_data.drop(columns=["price"]).iloc[0].to_dict()

    with TestClient(app) as client:
        response = client.post("/predict", json=sample)

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert isinstance(response.json()["prediction"], float)