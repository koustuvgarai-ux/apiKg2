
# import os

# import requests
# import streamlit as st


# # --------------------------------------------------
# # 1. Application configuration
# # --------------------------------------------------

# st.set_page_config(
#     page_title="ML Prediction Platform",
#     page_icon="🤖",
#     layout="centered"
# )


# # --------------------------------------------------
# # 2. API configuration
# # --------------------------------------------------

# API_BASE_URL = os.getenv(
#     "API_BASE_URL",
#     "http://127.0.0.1:8002"
# )

# PREDICTION_URL = f"{API_BASE_URL}/predict"
# HEALTH_URL = f"{API_BASE_URL}/health/ready"


# # --------------------------------------------------
# # 3. Page header
# # --------------------------------------------------

# st.title("ML Prediction Platform")

# st.caption(
#     "PyTorch model deployed using ONNX Runtime and FastAPI."
# )

# st.divider()


# # --------------------------------------------------
# # 4. Backend connection status
# # --------------------------------------------------

# st.sidebar.header("Backend Configuration")

# st.sidebar.write(
#     f"API URL: {API_BASE_URL}"
# )

# if st.sidebar.button("Check API Health"):

#     try:
#         response = requests.get(
#             HEALTH_URL,
#             timeout=5
#         )

#         response.raise_for_status()

#         st.sidebar.success("Backend is healthy.")

#     except requests.exceptions.RequestException as exc:

#         st.sidebar.error(
#             f"Backend connection failed: {exc}"
#         )


# # --------------------------------------------------
# # 5. Input form
# # --------------------------------------------------

# st.subheader("Enter Model Features")

# with st.form("prediction_form"):

#     feature_1 = st.number_input(
#         "Feature 1",
#         value=0.0,
#         step=0.1
#     )

#     feature_2 = st.number_input(
#         "Feature 2",
#         value=0.0,
#         step=0.1
#     )

#     feature_3 = st.number_input(
#         "Feature 3",
#         value=0.0,
#         step=0.1
#     )

#     feature_4 = st.number_input(
#         "Feature 4",
#         value=0.0,
#         step=0.1
#     )

#     submitted = st.form_submit_button(
#         "Generate Prediction",
#         use_container_width=True
#     )


# # --------------------------------------------------
# # 6. Send prediction request
# # --------------------------------------------------

# if submitted:

#     features = [
#         feature_1,
#         feature_2,
#         feature_3,
#         feature_4
#     ]

#     payload = {
#         "features": features
#     }

#     try:

#         with st.spinner("Running model inference..."):

#             response = requests.post(
#                 PREDICTION_URL,
#                 json=payload,
#                 timeout=15
#             )

#             response.raise_for_status()

#             result = response.json()

#         # Extract API response
#         prediction = result["prediction"]
#         message = result["message"]

#         # Display result
#         st.divider()

#         st.subheader("Prediction Result")

#         st.success(message)

#         st.metric(
#             label="Predicted Class",
#             value=prediction
#         )

#         if prediction == 1:

#             st.info(
#                 "Class 1: The sum of Feature 1 and "
#                 "Feature 2 is greater than zero."
#             )

#         else:

#             st.info(
#                 "Class 0: The sum of Feature 1 and "
#                 "Feature 2 is less than or equal to zero."
#             )

#         with st.expander("View API Response"):

#             st.json(result)

#         with st.expander("View Submitted Features"):

#             st.json(payload)

#     except requests.exceptions.HTTPError as exc:

#         st.error(
#             f"API returned an HTTP error: {exc}"
#         )

#         if exc.response is not None:

#             st.code(exc.response.text)

#     except requests.exceptions.RequestException as exc:

#         st.error(
#             f"Unable to connect to the backend: {exc}"
#         )

#     except (ValueError, KeyError, TypeError) as exc:

#         st.error(
#             f"Invalid response received from backend: {exc}"
#         )




import os

import streamlit as st

import sys

from pathlib import Path

# Resolve project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python module search path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import (
    APIClientError,
    check_api_health,
    predict
)

from frontend.components.input_form import (
    render_input_form
)

from frontend.components.result_view import (
    render_prediction_result
)


# 1. Application configuration

st.set_page_config(
    page_title="ML Prediction Platform",
    page_icon="🤖",
    layout="centered"
)


# 2. Backend configuration

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)


# 3. Application header

st.title("ML Prediction Platform")

st.caption(
    "PyTorch model deployed using ONNX Runtime and FastAPI."
)

st.divider()


# 4. Backend health check

st.sidebar.header("Backend Configuration")

st.sidebar.write(
    f"API URL: {API_BASE_URL}"
)

if st.sidebar.button(
    "Check API Health",
    key="check_api_health"
):
    try:
        health = check_api_health(API_BASE_URL)
        st.sidebar.success(
            f"Backend status: {health['status']}"
        )
    except APIClientError as exc:
        st.sidebar.error(str(exc))

# 4. Main prediction form
submitted, uploaded = render_input_form()

# 5. Prediction execution
if submitted:
    if uploaded is None:
        st.warning("Upload a clothing image first.")
    else:
        try:
            with st.spinner("Running model inference..."):
                result = predict(
                    base_url=API_BASE_URL,
                    image=uploaded.getvalue(),
                    filename=uploaded.name
                )

            render_prediction_result(
                result=result
            )

        except APIClientError as exc:
            st.error(f"Prediction failed: {exc}")
