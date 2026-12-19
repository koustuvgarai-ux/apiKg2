
import pytest
import requests

from frontend.api_client import (
    APIClientError,
    check_api_health,
    predict
)


class FakeResponse:

    def __init__(
        self,
        data,
        status_code=200,
        text=""
    ):

        self.data = data
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):

        if self.status_code >= 400:

            raise requests.HTTPError(
                f"HTTP {self.status_code}",
                response=self
            )

    def json(self):

        if isinstance(self.data, Exception):
            raise self.data

        return self.data


def test_health_check_success(monkeypatch):

    def fake_request(**kwargs):

        assert kwargs["method"] == "GET"
        assert kwargs["url"] == "http://localhost:8002/health/ready"

        return FakeResponse({
            "status": "ready",
            "model": "loaded"
        })

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    result = check_api_health(
        "http://localhost:8002/"
    )

    assert result["status"] == "ready"


def test_prediction_success(monkeypatch):

    def fake_request(**kwargs):

        assert kwargs["method"] == "POST"
        assert kwargs["url"] == "http://localhost:8002/predict"

        assert kwargs["files"]["file"][1] == b"image"

        return FakeResponse({
            "prediction": 1,
            "message": "Prediction successful"
        })

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    result = predict(
        base_url="http://localhost:8002",
        image=b"image"
    )

    assert result["prediction"] == 1
    assert result["message"] == "Prediction successful"


def test_prediction_http_error(monkeypatch):

    def fake_request(**kwargs):

        return FakeResponse(
            data={"detail": "Invalid features"},
            status_code=422,
            text="Invalid features"
        )

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="HTTP 422"
    ):

        predict(
            "http://localhost:8002",
            b"image"
        )


def test_prediction_connection_error(monkeypatch):

    def fake_request(**kwargs):

        raise requests.ConnectionError(
            "Connection refused"
        )

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="Unable to communicate"
    ):

        predict(
            "http://localhost:8002",
            b"image"
        )


def test_prediction_timeout(monkeypatch):

    def fake_request(**kwargs):

        raise requests.Timeout(
            "Request timed out"
        )

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="timed out"
    ):

        predict(
            "http://localhost:8002",
            b"image"
        )


def test_invalid_json_response(monkeypatch):

    def fake_request(**kwargs):

        return FakeResponse(
            data=ValueError("Invalid JSON")
        )

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="invalid JSON"
    ):

        predict(
            "http://localhost:8002",
            b"image"
        )


def test_invalid_prediction_response_schema(monkeypatch):

    def fake_request(**kwargs):

        return FakeResponse({
            "prediction": "one",
            "message": "Prediction successful"
        })

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="expected prediction schema"
    ):

        predict(
            "http://localhost:8002",
            b"image"
        )


def test_prediction_rejects_non_object_json(monkeypatch):

    def fake_request(**kwargs):

        return FakeResponse(
            data=[1, 2, 3]
        )

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="must be a JSON object"
    ):

        predict(
            base_url="http://localhost:8002",
            image=b"image"
        )


def test_health_check_rejects_non_ready_status(monkeypatch):

    def fake_request(**kwargs):

        return FakeResponse({
            "status": "unavailable",
            "model": "not_loaded"
        })

    monkeypatch.setattr(
        "frontend.api_client.requests.request",
        fake_request
    )

    with pytest.raises(
        APIClientError,
        match="backend is not ready"
    ):

        check_api_health(
            base_url="http://localhost:8002"
        )
