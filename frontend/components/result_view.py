
import streamlit as st


def render_prediction_result(
    result: dict
):

    prediction = result["prediction"]
    message = result["message"]

    st.divider()

    st.subheader("Prediction Result")

    st.success(message)

    st.metric(
        label="Predicted Class",
        value=prediction
    )

    with st.expander("View API Response"):

        st.json(result)
