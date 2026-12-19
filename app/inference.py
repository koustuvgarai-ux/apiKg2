# import numpy as np
# import onnxruntime as ort


# # class ONNXModel:

# #     def __init__(self, model_path):

# #         self.session = ort.InferenceSession(

# #             model_path,

# #             providers=[
# #                 "CPUExecutionProvider"
# #             ]
# #         )

# from pathlib import Path

# import onnxruntime as ort


# class ONNXModel:

#     def __init__(self):

#         # Find project root
#         BASE_DIR = Path(__file__).resolve().parent.parent

#         # Construct absolute model path
#         MODEL_PATH = BASE_DIR / "artifacts" / "model.onnx"

#         # Validate model existence
#         if not MODEL_PATH.exists():
#             raise FileNotFoundError(
#                 f"ONNX model not found: {MODEL_PATH}"
#             )

#         # Load ONNX model
#         self.session = ort.InferenceSession(
#             str(MODEL_PATH),
#             providers=["CPUExecutionProvider"]
#         )


#     def predict(self, features):

#         # Convert input to NumPy
#         input_array = np.asarray(
#             features,
#             dtype=np.float32
#         )

#         # Add batch dimension
#         input_array = input_array.reshape(-1, 4)

#         # Get model input name
#         input_name = self.session.get_inputs()[0].name

#         # Execute model
#         outputs = self.session.run(

#             None,

#             {
#                 input_name: input_array
#             }
#         )

#         # Extract logits
#         logits = outputs[0]

#         # Get predicted classes
#         predictions = np.argmax(
#             logits,
#             axis=1
#         )

#         return predictions.tolist()





import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


# Resolve the default ONNX model path.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "fashion_classifier.onnx"
)


class ONNXModel:

    def __init__(
        self,
        model_path: str | Path | None = None
    ):

        # Allow an optional custom model path.
        self.model_path = Path(
            model_path or DEFAULT_MODEL_PATH
        ).expanduser().resolve()

        # Validate that the model file exists.
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {self.model_path}"
            )

        contract_path = (
            self.model_path.parent
            / "fashion_classifier_contract.json"
        )

        if not contract_path.is_file():
            raise FileNotFoundError(
                f"Model contract not found: {contract_path}"
            )

        contract = json.loads(
            contract_path.read_text(encoding="utf-8")
        )

        self.class_names = list(contract["class_names"])

        if len(self.class_names) != 10:
            raise ValueError(
                "The model contract must list ten class names."
            )

        # Create the ONNX Runtime inference session.
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"]
        )

        # Cache the model input name.
        self.input_name = (
            self.session.get_inputs()[0].name
        )

        if self.input_name != contract["input_name"]:
            raise ValueError(
                "ONNX input name does not match the model contract."
            )

    def predict(self, image_bytes):

        # Resize one photo to the 28 x 28 grayscale model input.
        try:

            with Image.open(
                io.BytesIO(image_bytes)
            ) as image:

                grayscale = image.convert("L").resize(
                    (28, 28),
                    Image.Resampling.BILINEAR
                )

                # Copy pixels out before the image is closed.
                pixels = np.array(
                    grayscale,
                    dtype=np.float32,
                    copy=True
                )

        except OSError as exc:

            raise ValueError(
                "Could not read that file as an image."
            ) from exc

        pixels /= 255.0

        input_array = np.ascontiguousarray(
            pixels.reshape(1, 1, 28, 28)
        )

        # Execute ONNX Runtime inference.
        outputs = self.session.run(
            None,
            {
                self.input_name: input_array
            }
        )

        # Extract model logits.
        logits = outputs[0]

        if logits.shape != (1, len(self.class_names)):
            raise RuntimeError(
                "Model output does not match the class names."
            )

        # Convert logits into predicted class IDs.
        predictions = np.argmax(
            logits,
            axis=1
        )

        return predictions.tolist()
