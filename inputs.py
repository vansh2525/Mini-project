from typing import Dict

import streamlit as st


def render_user_input_panel() -> Dict:
    """Render athlete self-report inputs."""
    st.subheader("Athlete Status Inputs")

    col1, col2 = st.columns(2)
    with col1:
        fatigue_level = st.slider("Fatigue level (1-10)", min_value=1, max_value=10, value=5)
        sleep_hours = st.number_input("Sleep hours", min_value=0.0, max_value=12.0, value=7.0)
        water_intake = st.number_input(
            "Water intake (liters)", min_value=0.0, max_value=10.0, value=2.0, step=0.1
        )

    with col2:
        training_duration = st.number_input(
            "Training duration (hours)",
            min_value=0.0,
            max_value=8.0,
            value=1.5,
            step=0.1,
        )
        stress_level = st.slider("Stress level (1-10)", min_value=1, max_value=10, value=5)
        muscle_soreness = st.radio("Muscle soreness", options=["No", "Yes"], horizontal=True)

    return {
        "fatigue_level": fatigue_level,
        "sleep_hours": sleep_hours,
        "water_intake": water_intake,
        "training_duration": training_duration,
        "stress_level": stress_level,
        "muscle_soreness": muscle_soreness,
    }
