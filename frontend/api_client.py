
import requests


class APIClientError(Exception):
    """Raised when communication with the prediction API fails."""


def _request_json(
    method: str,
    url: str,
    timeout: int = 10,
    payload: dict | None = None,
    files: dict | None = None
) -> dict:

    try:
        response = requests.request(
            method=method,
            url=url,
            json=payload,
            files=files,
            timeout=timeout
        )

        response.raise_for_status()

    except requests.exceptions.HTTPError as exc:

        status_code = exc.response.status_code
        detail = exc.response.text

        raise APIClientError(
            f"API returned HTTP {status_code}: {detail}"
        ) from exc

    except requests.exceptions.Timeout as exc:

        raise APIClientError(
            "The API request timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:

        raise APIClientError(
            f"Unable to communicate with the API: {exc}"
        ) from exc

    try:
        result = response.json()

    except ValueError as exc:

        raise APIClientError(
            "The API returned an invalid JSON response."
        ) from exc

    if not isinstance(result, dict):

        raise APIClientError(
            "The API response must be a JSON object."
        )

    return result


def check_api_health(
    base_url: str,
    timeout: int = 5
) -> dict:

    url = f"{base_url.rstrip('/')}/health/ready"

    result = _request_json(
        method="GET",
        url=url,
        timeout=timeout
    )

    if result.get("status") != "ready":

        raise APIClientError(
            "The backend is not ready."
        )

    return result


def predict(
    base_url: str,
    image: bytes,
    filename: str = "image.png",
    timeout: int = 15
) -> dict:

    url = f"{base_url.rstrip('/')}/predict"

    result = _request_json(
        method="POST",
        url=url,
        timeout=timeout,
        files={
            "file": (
                filename,
                image,
                "application/octet-stream"
            )
        }
    )

    if (
        not isinstance(result.get("prediction"), int)
        or isinstance(result.get("prediction"), bool)
        or not isinstance(result.get("message"), str)
    ):

        raise APIClientError(
            "The API response does not match the expected prediction schema."
        )

    return result
