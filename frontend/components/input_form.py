import streamlit as st


def render_input_form():

    st.subheader("Clothing image")

    with st.form("prediction_form"):

        uploaded = st.file_uploader(
            "Upload a clothing photo",
            type=["png", "jpg", "jpeg", "webp"],
            key="clothing_image"
        )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True,
            key="submit_prediction"
        )

    return submitted, uploaded
