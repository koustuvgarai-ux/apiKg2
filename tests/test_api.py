
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(monkeypatch):
    """
    Replace the real ONNX model with a fake model.

    This keeps API tests independent of ONNX Runtime.
    """

    class FakeONNXModel:

        model_path = Path("fake-model.onnx")

        class_names = [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot"
        ]

        def predict(self, image):
            if image == b"bad":
                raise ValueError(
                    "Could not read that file as an image."
                )
            return [1]

    monkeypatch.setattr(
        "app.main.ONNXModel",
        FakeONNXModel
    )

    # The context manager triggers FastAPI lifespan.
    with TestClient(app) as test_client:
        yield test_client


def test_liveness(client):

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive"
    }


def test_readiness(client):

    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model": "loaded"
    }


def test_prediction_success(client):

    response = client.post(
        "/predict",
        files={
            "file": ("image.png", b"image", "image/png")
        }
    )

    assert response.status_code == 200

    assert response.json() == {
        "prediction": 1,
        "message": "Trouser"
    }


def test_missing_file(client):

    response = client.post("/predict")

    assert response.status_code == 422


def test_upload_too_large(client, monkeypatch):

    monkeypatch.setattr(
        "app.main.MAX_UPLOAD_BYTES",
        4
    )

    response = client.post(
        "/predict",
        files={
            "file": ("image.png", b"12345", "image/png")
        }
    )

    assert response.status_code == 413


def test_unreadable_image(client):

    response = client.post(
        "/predict",
        files={
            "file": ("notes.txt", b"bad", "text/plain")
        }
    )

    assert response.status_code == 400


def test_model_not_ready(client):

    client.app.state.model = None

    response = client.get("/health/ready")

    assert response.status_code == 503


def test_prediction_when_model_not_ready(client):

    client.app.state.model = None

    response = client.post(
        "/predict",
        files={
            "file": ("image.png", b"image", "image/png")
        }
    )

    assert response.status_code == 503


def test_prediction_internal_error(client):

    def failing_prediction(image):
        raise RuntimeError("Simulated inference failure")

    client.app.state.model.predict = failing_prediction

    response = client.post(
        "/predict",
        files={
            "file": ("image.png", b"image", "image/png")
        }
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Internal prediction error"
    }
