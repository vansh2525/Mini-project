from datetime import datetime
from typing import Dict, List

import pandas as pd
import streamlit as st

from auth import login_user, register_user
from emotion_detection import detect_emotion_from_image_bytes, run_realtime_emotion_detection
from inputs import render_user_input_panel
from model import calculate_risk, fuse_emotion_and_inputs, normalize_inputs, predict_likely_injury
from utils import ensure_data_files


st.set_page_config(
    page_title="Emotion-Based Early Sports Injury Prediction",
    page_icon="🏃",
    layout="wide",
)


def apply_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f6f8ff 0%, #eef2ff 100%);
            font-size: 16px;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            background: linear-gradient(120deg, #1d4ed8 0%, #4338ca 100%);
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            color: #ffffff;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25);
        }
        .hero-title {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .hero-subtitle {
            margin-top: 0.35rem;
            font-size: 1.02rem;
            opacity: 0.95;
        }
        .panel-card {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid #dbe4ff;
            border-radius: 12px;
            padding: 1rem 1rem 0.75rem 1rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 8px 22px rgba(20, 41, 82, 0.06);
            backdrop-filter: blur(2px);
        }
        .section-title {
            margin: 0 0 0.3rem 0;
            color: #1e293b;
            font-weight: 700;
            font-size: 1.14rem;
        }
        .section-text {
            margin: 0;
            color: #334155;
            font-size: 0.98rem;
            line-height: 1.45;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #0f172a !important;
            letter-spacing: 0.1px;
        }
        h1 { font-size: 2rem !important; }
        h2 { font-size: 1.6rem !important; }
        h3 { font-size: 1.3rem !important; }
        p, li, label, span, div {
            font-size: 1rem;
        }
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stMarkdownContainer"] span {
            color: #0f172a;
            line-height: 1.5;
        }
        div[data-testid="stForm"] {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid #dbe4ff;
            border-radius: 12px;
            padding: 0.8rem 1rem;
        }
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] p,
        div[data-testid="stForm"] span {
            color: #0f172a !important;
            font-weight: 600;
        }
        div[data-testid="stForm"] input {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #c7d2fe !important;
        }
        div[data-testid="stForm"] input::placeholder {
            color: #64748b !important;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid #dbe4ff;
        }
        div[data-testid="stTabs"] button[role="tab"] p {
            color: #0f172a !important;
            font-weight: 700;
            font-size: 1rem;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] p {
            color: #1d4ed8 !important;
        }
        div[data-testid="stButton"] > button {
            border-radius: 10px;
            border: 1px solid #cbd5ff;
            font-weight: 600;
            font-size: 1rem;
            transition: all 0.2s ease;
        }
        div[data-testid="stButton"] > button:hover {
            border-color: #6d7dff;
            box-shadow: 0 6px 14px rgba(67, 56, 202, 0.18);
            transform: translateY(-1px);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #dbe4ff;
            border-radius: 12px;
            overflow: hidden;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 1rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
        }
        div[data-testid="stAlert"] {
            font-size: 1rem !important;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "authenticated": False,
        "current_user": {},
        "emotion_data": {"emotion": "Neutral", "confidence": 0.5, "raw_scores": {}},
        "prediction_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def auth_screen() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <p class="hero-title">Emotion-Based Early Sports Injury Prediction</p>
            <p class="hero-subtitle">Secure access to your athlete readiness dashboard.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")

        if submitted:
            success, message, user = login_user(email, password)
            if success:
                st.session_state["authenticated"] = True
                st.session_state["current_user"] = user
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    with tab_register:
        with st.form("register_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email", key="register_email")
            password = st.text_input("Password", type="password", key="register_password")
            submitted = st.form_submit_button("Create Account")

        if submitted:
            success, message = register_user(name, email, password)
            if success:
                st.success(message)
            else:
                st.error(message)


def push_history(record: Dict) -> None:
    history: List[Dict] = st.session_state["prediction_history"]
    history.append(record)
    st.session_state["prediction_history"] = history[-5:]


def render_risk_indicator(color: str, risk_level: str, risk_score: float) -> None:
    color_map = {"green": "#2ca02c", "orange": "#ffb000", "red": "#e63946"}
    display_color = color_map.get(color, "#2ca02c")
    st.markdown(
        (
            "<div style='padding: 14px; border-radius: 8px; "
            f"background-color:{display_color}; color:white; font-size:18px; text-align:center;'>"
            f"Risk Level: <b>{risk_level}</b> | Score: <b>{risk_score:.2f}</b></div>"
        ),
        unsafe_allow_html=True,
    )


def render_quick_metrics(emotion_data: Dict, history: List[Dict]) -> None:
    latest_risk = history[-1]["risk_score"] if history else 0.0
    avg_risk = sum(item["risk_score"] for item in history) / len(history) if history else 0.0
    recent_level = history[-1]["risk_level"] if history else "N/A"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Emotion", emotion_data["emotion"])
    col2.metric("Emotion Confidence", f"{emotion_data['confidence']:.2f}")
    col3.metric("Latest Risk Score", f"{latest_risk:.2f}")
    col4.metric("Average Risk (Last 5)", f"{avg_risk:.2f}", delta=recent_level)


def render_prediction_summary(result: Dict, fused: Dict, injury_prediction: Dict) -> None:
    st.subheader("Prediction Output")
    render_risk_indicator(result["color"], result["risk_level"], result["risk_score"])
    st.progress(result["confidence"], text=f"Confidence Score: {result['confidence']:.2f}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Stress Score", f"{fused['final_stress']:.2f}")
    c2.metric("Fatigue Score", f"{fused['final_fatigue']:.2f}")
    c3.metric("Sleep Inverse", f"{fused['sleep_inverse']:.2f}")

    st.warning(f"Likely Injury Type: {injury_prediction['likely_injury']}")
    st.warning(f"Why: {injury_prediction['injury_reason']}")
    st.markdown("**Precautions to reduce injury risk:**")
    for tip in injury_prediction.get("precautions", []):
        st.markdown(f"- {tip}")
    st.info(f"Recommendation: {result['recommendation']}")
    if result["risk_level"] == "High":
        st.error("ALERT: High injury risk detected. Stop training and recover first.")

    st.subheader("Explainable AI - Factor Contributions")
    contribution_labels = {
        "stress_contribution": "Stress",
        "fatigue_contribution": "Fatigue",
        "sleep_contribution": "Sleep Inverse",
        "recovery_contribution": "Recovery Strain",
    }
    contrib_df = pd.DataFrame(
        [
            {"Factor": contribution_labels.get(key, key), "Contribution": value}
            for key, value in result["contributions"].items()
        ]
    ).sort_values("Contribution", ascending=False)
    st.bar_chart(contrib_df.set_index("Factor"))


def render_history_section(history: List[Dict]) -> None:
    st.divider()
    st.subheader("Recent Prediction History (Last 5)")
    if not history:
        st.caption("No predictions yet. Run emotion detection and click Predict Injury Risk.")
        return

    hist_df = pd.DataFrame(history)
    hist_df = hist_df.reset_index(drop=True)
    hist_df["prediction_id"] = hist_df.index + 1
    st.dataframe(hist_df, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["Risk Trend", "Fatigue & Stress", "Confidence"])
    with tab1:
        if len(hist_df) < 2:
            st.caption("Only one prediction so far, showing snapshot chart.")
            st.bar_chart(hist_df.set_index("prediction_id")["risk_score"])
        else:
            st.line_chart(hist_df.set_index("prediction_id")["risk_score"])
    with tab2:
        trend_df = hist_df.set_index("prediction_id")[["fatigue_score", "stress_score"]]
        if len(hist_df) < 2:
            st.caption("Only one prediction so far, showing snapshot chart.")
            st.bar_chart(trend_df)
        else:
            st.line_chart(trend_df)
    with tab3:
        if len(hist_df) < 2:
            st.caption("Only one prediction so far, showing snapshot chart.")
            st.bar_chart(hist_df.set_index("prediction_id")["confidence"])
        else:
            st.line_chart(hist_df.set_index("prediction_id")["confidence"])


def dashboard() -> None:
    user_name = st.session_state["current_user"].get("name", "Athlete")
    st.markdown(
        f"""
        <div class="hero-card">
            <p class="hero-title">Welcome, {user_name}</p>
            <p class="hero-subtitle">Monitor emotional and physical readiness before training.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = st.session_state["prediction_history"]
    top_col1, top_col2 = st.columns([4, 1])
    with top_col2:
        if st.button("Logout"):
            st.session_state["authenticated"] = False
            st.session_state["current_user"] = {}
            st.rerun()

    with top_col1:
        st.caption("Live dashboard for emotion-informed injury risk prediction.")

    render_quick_metrics(st.session_state["emotion_data"], history)
    st.divider()

    left, right = st.columns([1.2, 1.8])

    with left:
        st.markdown(
            """
            <div class="panel-card">
                <p class="section-title">Live Emotion Detection</p>
                <p class="section-text">Run a short webcam scan to capture current emotional state.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start Emotion Scan"):
            detected = run_realtime_emotion_detection(duration_seconds=6)
            if detected:
                st.session_state["emotion_data"] = detected
                st.success("Emotion scan completed.")

        st.markdown("**Or detect from a clicked/uploaded image**")
        clicked_image = st.camera_input("Capture a photo for emotion detection")
        uploaded_image = st.file_uploader(
            "Upload an image (jpg/jpeg/png)", type=["jpg", "jpeg", "png"]
        )
        # Prefer uploaded file when present to avoid stale camera frames dominating selection.
        image_source = uploaded_image if uploaded_image is not None else clicked_image
        if st.button("Detect Emotion From Image", use_container_width=True):
            if image_source is None:
                st.warning("Capture or upload an image first.")
            else:
                detected_from_image = detect_emotion_from_image_bytes(image_source.getvalue())
                if detected_from_image is None:
                    st.error("Could not process the selected image.")
                else:
                    st.session_state["emotion_data"] = detected_from_image
                    st.success("Emotion detected from image.")

        emotion_data = st.session_state["emotion_data"]
        st.info(
            f"Current Emotion: **{emotion_data.get('display_emotion', emotion_data['emotion'])}** "
            f"(Confidence: **{emotion_data['confidence']:.2f}**)"
        )

    with right:
        st.markdown(
            """
            <div class="panel-card">
                <p class="section-title">Physical Readiness Inputs</p>
                <p class="section-text">Add stress, fatigue, sleep, and training context.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        user_inputs = render_user_input_panel()
        predict_now = st.button("Predict Injury Risk", type="primary", use_container_width=True)

    if predict_now:
        normalized = normalize_inputs(user_inputs)
        emotion_data = st.session_state["emotion_data"]
        fused = fuse_emotion_and_inputs(
            detected_emotion=emotion_data["emotion"],
            normalized_inputs=normalized,
            emotion_confidence=emotion_data["confidence"],
        )
        result = calculate_risk(fused, emotion_data["confidence"])
        injury_prediction = predict_likely_injury(
            fused,
            normalized,
            emotion_data["emotion"],
            emotion_data["confidence"],
        )

        record = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "risk_score": result["risk_score"],
            "risk_level": result["risk_level"],
            "confidence": result["confidence"],
            "fatigue_score": fused["final_fatigue"],
            "stress_score": fused["final_stress"],
            "sleep_inverse": fused["sleep_inverse"],
        }
        push_history(record)

        render_prediction_summary(result, fused, injury_prediction)

    render_history_section(st.session_state["prediction_history"])


def main() -> None:
    apply_custom_styles()
    ensure_data_files()
    init_session_state()
    if not st.session_state["authenticated"]:
        auth_screen()
        return
    dashboard()


if __name__ == "__main__":
    main()
