
import pytest

from streamlit.testing.v1 import AppTest


# APP_PATH = "frontend/streamlit_app.py"

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APP_PATH = PROJECT_ROOT / "frontend" / "streamlit_app.py"


def test_streamlit_application_renders():
    at = AppTest.from_file(
        APP_PATH,
        default_timeout=10
    ).run()

    assert not at.exception
    assert at.title[0].value == "ML Prediction Platform"
    assert len(at.file_uploader) == 1

    assert any(
        button.label == "Generate Prediction"
        for button in at.button
    )

    assert any(
        button.label == "Check API Health"
        for button in at.button
    )


def test_prediction_success(monkeypatch):

    def fake_predict(base_url, image, filename="image.png", timeout=15):
        assert image == b"sample"

        return {
            "prediction": 1,
            "message": "Trouser"
        }

    monkeypatch.setattr(
        "frontend.api_client.predict",
        fake_predict
    )

    at = AppTest.from_file(
        APP_PATH,
        default_timeout=10
    ).run()

    at.file_uploader[0].upload(
        "sample.png",
        b"sample",
        "image/png"
    )

    at.button(key="submit_prediction").click().run()

    assert not at.exception

    assert any(
        metric.label == "Predicted Class"
        and str(metric.value) == "1"
        for metric in at.metric
    )


def test_prediction_api_error(monkeypatch):

    from frontend.api_client import APIClientError

    def fake_predict(**kwargs):
        raise APIClientError("Backend unavailable")

    monkeypatch.setattr(
        "frontend.api_client.predict",
        fake_predict
    )

    at = AppTest.from_file(
        APP_PATH,
        default_timeout=10
    ).run()

    at.file_uploader[0].upload(
        "sample.png",
        b"sample",
        "image/png"
    )

    at.button(key="submit_prediction").click().run()

    assert not at.exception

    assert any(
        "Backend unavailable" in element.value
        for element in at.error
    )


def test_backend_health_check_success(monkeypatch):

    def fake_health(base_url, timeout=5):
        return {
            "status": "ready",
            "model": "loaded"
        }

    monkeypatch.setattr(
        "frontend.api_client.check_api_health",
        fake_health
    )

    at = AppTest.from_file(
        APP_PATH,
        default_timeout=10
    ).run()

    at.button(key="check_api_health").click().run()

    assert not at.exception

    assert any(
        "Backend status: ready" in element.value
        for element in at.success
    )


def test_backend_health_check_failure(monkeypatch):

    from frontend.api_client import APIClientError

    def fake_health(base_url, timeout=5):
        raise APIClientError("Backend is unavailable")

    monkeypatch.setattr(
        "frontend.api_client.check_api_health",
        fake_health
    )

    at = AppTest.from_file(
        APP_PATH,
        default_timeout=10
    ).run()

    at.button(key="check_api_health").click().run()

    assert not at.exception

    assert any(
        "Backend is unavailable" in element.value
        for element in at.error
    )
