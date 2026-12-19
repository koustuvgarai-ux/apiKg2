
import io

import pytest
from PIL import Image

from app.inference import ONNXModel

from app.inference import (
    ONNXModel,
    DEFAULT_MODEL_PATH
)

@pytest.fixture(scope="module")
def model():

    return ONNXModel()


def _png() -> bytes:

    buffer = io.BytesIO()

    Image.new("L", (28, 28), color=0).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def test_real_model_loads(model):

    assert model.session is not None

    assert model.input_name == "images"

    assert len(model.class_names) == 10


def test_real_model_prediction(model):

    predictions = model.predict(_png())

    assert isinstance(predictions, list)

    assert len(predictions) == 1

    assert predictions[0] in range(10)


def test_real_model_rejects_unreadable_image(model):

    with pytest.raises(ValueError):

        model.predict(b"not-an-image")


def test_missing_model_file_raises_error(tmp_path):

    missing_model_path = tmp_path / "missing_model.onnx"

    with pytest.raises(
        FileNotFoundError,
        match="ONNX model not found"
    ):
        ONNXModel(model_path=missing_model_path)


def test_custom_model_path_loads():

    custom_model_path = (
        DEFAULT_MODEL_PATH
    )

    model = ONNXModel(
        model_path=custom_model_path
    )

    assert model.model_path == custom_model_path.resolve()