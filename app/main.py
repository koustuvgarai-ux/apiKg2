# def main():
#     print("Hello from pytorch-onnx-fastapi!")


# if __name__ == "__main__":
#     main()


# from fastapi import FastAPI, HTTPException

# from app.inference import ONNXModel

# from app.schemas import (
#     PredictionRequest,
#     PredictionResponse
# )


# # Create FastAPI application
# app = FastAPI(
#     title="PyTorch to ONNX API",
#     version="1.0.0"
# )


# # Load model once during application startup

# # model = ONNXModel(
# #     "artifacts/model.onnx"
# # )
# model = ONNXModel()

# # Health endpoint
# @app.get("/health")
# def health_check():

#     return {
#         "status": "healthy",
#         "model": "loaded"
#     }


# # Prediction endpoint
# @app.post(
#     "/predict",
#     response_model=PredictionResponse
# )
# def predict(request: PredictionRequest):

#     try:

#         prediction = model.predict(
#             request.features
#         )

#         return {
#             "prediction": prediction[0],
#             "message": "Prediction successful"
#         }

#     except Exception as error:

#         raise HTTPException(
#             status_code=500,
#             detail=str(error)
#         )




import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile
)

from app.inference import ONNXModel

from app.schemas import (
    PredictionResponse
)


# Configure application logging.
logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


# Manage application startup and shutdown.
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Application startup initiated")

    app.state.model = None

    try:

        # Load the model once during startup.
        app.state.model = ONNXModel()

        logger.info(
            "ONNX model loaded successfully: %s",
            app.state.model.model_path
        )

        # Application accepts requests after this point.
        yield

    finally:

        # Release the application reference.
        app.state.model = None

        logger.info(
            "Application shutdown completed"
        )


# Create the FastAPI application.
app = FastAPI(
    title="PyTorch to ONNX API",
    version="1.0.0",
    lifespan=lifespan
)


# Liveness check: Is the application process responding?
@app.get("/health/live")
def liveness_check():

    return {
        "status": "alive"
    }


# Readiness check: Is the model initialized?
@app.get("/health/ready")
@app.get("/health", include_in_schema=False)
def readiness_check(request: Request):

    model = getattr(
        request.app.state,
        "model",
        None
    )

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    return {
        "status": "ready",
        "model": "loaded"
    }


# Prediction endpoint.
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    http_request: Request,
    file: UploadFile = File(...)
):

    model = getattr(
        http_request.app.state,
        "model",
        None
    )

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    # Read one byte past the limit so a large file is rejected
    # without keeping the rest of it.
    image_bytes = file.file.read(
        MAX_UPLOAD_BYTES + 1
    )

    if len(image_bytes) > MAX_UPLOAD_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Image is larger than 5 MB."
        )

    try:

        prediction = model.predict(
            image_bytes
        )

        predicted_class = prediction[0]

        return {
            "prediction": predicted_class,
            "message": model.class_names[predicted_class]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Prediction request failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )
