import streamlit as st
from frontend.components.result_view import render_prediction_result


def test_render_class_zero_result():
    result = {
        "prediction": 0,
        "message": "T-shirt/top"
    }

    render_prediction_result(
        result=result
    )