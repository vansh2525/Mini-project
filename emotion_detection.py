import time
from typing import Dict, Optional

import cv2
import numpy as np
import streamlit as st
try:
    from deepface import DeepFace
except Exception:
    DeepFace = None

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PROFILE_FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


EMOTION_MAP = {
    "angry": "Stress",
    "fear": "Stress",
    "disgust": "Stress",
    "sad": "Fatigue",
    "neutral": "Neutral",
    "happy": "Calm",
    "surprise": "Stress",
}


def map_emotion_label(deepface_emotion: str) -> str:
    """Map DeepFace emotion labels to app-level emotion buckets."""
    return EMOTION_MAP.get(deepface_emotion.lower(), "Neutral")


def detect_emotion_from_frame(frame: np.ndarray) -> Dict:
    """
    Detect emotion from a single frame.
    Returns model bucket emotion, display emotion, confidence, and raw scores.
    """
    if DeepFace is None:
        return detect_emotion_with_opencv_fallback(frame)

    try:
        result = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True,
        )
        if isinstance(result, list):
            result = result[0]

        dominant = str(result.get("dominant_emotion", "neutral")).lower()
        emotion_scores = result.get("emotion", {})
        app_label = map_emotion_label(dominant)
        confidence = float(emotion_scores.get(dominant, 0.0)) / 100.0
        return {
            "emotion": app_label,
            "display_emotion": dominant.capitalize(),
            "confidence": confidence,
            "raw_scores": emotion_scores,
            "source": "deepface",
        }
    except Exception:
        return detect_emotion_with_opencv_fallback(frame)


def detect_emotion_with_opencv_fallback(frame: np.ndarray) -> Dict:
    """
    Fallback emotion estimation without DeepFace.
    Uses face/smile cues from OpenCV cascades to provide a practical estimate.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        faces = FACE_CASCADE.detectMultiScale(
            equalized, scaleFactor=1.08, minNeighbors=4, minSize=(35, 35)
        )
    if len(faces) == 0:
        faces = PROFILE_FACE_CASCADE.detectMultiScale(
            equalized, scaleFactor=1.1, minNeighbors=4, minSize=(35, 35)
        )
    if len(faces) == 0:
        enlarged = cv2.resize(equalized, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        enlarged_faces = FACE_CASCADE.detectMultiScale(
            enlarged, scaleFactor=1.08, minNeighbors=4, minSize=(50, 50)
        )
        if len(enlarged_faces) > 0:
            faces = np.array(
                [[int(x / 1.5), int(y / 1.5), int(w / 1.5), int(h / 1.5)] for x, y, w, h in enlarged_faces]
            )

    face_detected = len(faces) > 0
    if not face_detected:
        # If no face is detected, infer with global scene cues.
        brightness_n = float(np.mean(gray)) / 255.0
        contrast_n = min(float(np.std(gray)) / 90.0, 1.0)
        sharpness_n = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 350.0, 1.0)
        smile_score = 0.0
        eye_presence = 0.0
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi_gray = gray[y : y + h, x : x + w]
        roi_eq = cv2.equalizeHist(roi_gray)
        eyes = EYE_CASCADE.detectMultiScale(roi_eq, scaleFactor=1.1, minNeighbors=6, minSize=(15, 15))
        smiles = SMILE_CASCADE.detectMultiScale(
            roi_eq, scaleFactor=1.5, minNeighbors=8, minSize=(20, 20)
        )
        brightness_n = float(np.mean(roi_gray)) / 255.0
        contrast_n = min(float(np.std(roi_gray)) / 90.0, 1.0)
        sharpness_n = min(float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()) / 350.0, 1.0)

        face_area = float(w * h) if (w > 0 and h > 0) else 1.0
        largest_smile_area = (
            max((sw * sh for _, _, sw, sh in smiles), default=0.0) / face_area
        )
        smile_count_term = min(len(smiles) / 3.0, 1.0)
        smile_score = min((0.65 * largest_smile_area * 10.0) + (0.35 * smile_count_term), 1.0)
        eye_presence = min(len(eyes) / 2.0, 1.0)

    # Score-based emotion voting to avoid a single repeated class.
    if not face_detected:
        # Without face landmarks, keep neutral-biased but still responsive.
        scores = {
            "happy": 0.18 + (0.35 * brightness_n),
            "sad": 0.15 + (0.40 * (1.0 - brightness_n)),
            "angry": 0.14 + (0.30 * contrast_n),
            "surprise": 0.12 + (0.30 * brightness_n) + (0.20 * contrast_n),
            "neutral": 0.34 + (0.32 * (1.0 - abs(brightness_n - 0.5) * 1.6)),
        }
    else:
        scores = {
            "happy": (
                0.15
                + (1.35 * smile_score)
                + (0.18 * brightness_n)
                + (0.12 * sharpness_n)
            ),
            "sad": (
                0.12
                + (0.65 * (1.0 - brightness_n))
                + (0.45 * (1.0 - sharpness_n))
                + (0.22 * (1.0 - smile_score))
            ),
            "angry": (
                0.10
                + (0.70 * contrast_n)
                + (0.25 * eye_presence)
                + (0.20 * (1.0 - smile_score))
            ),
            "surprise": (
                0.08
                + (0.55 * brightness_n)
                + (0.40 * contrast_n)
                + (0.32 * eye_presence)
                + (0.10 * smile_score)
            ),
            "neutral": (
                0.20
                + (0.34 * (1.0 - abs(brightness_n - 0.52) * 1.9))
                + (0.24 * (1.0 - abs(contrast_n - 0.45) * 1.8))
                + (0.18 * (1.0 - smile_score))
            ),
        }
    dominant = max(scores, key=scores.get)

    # Convert scores to percentage-like values.
    logits = np.array(list(scores.values()), dtype=np.float64)
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    labels = list(scores.keys())
    raw_scores = {label: float(prob * 100.0) for label, prob in zip(labels, probs)}

    sorted_probs = np.sort(probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else float(sorted_probs[0])
    confidence = max(0.35, min(0.92, float(sorted_probs[0] + (0.6 * margin))))

    app_label = map_emotion_label(dominant)
    # Keep shape compatible with DeepFace-style score keys.
    raw_scores.setdefault("fear", 0.0)
    raw_scores.setdefault("disgust", 0.0)
    return {
        "emotion": app_label,
        "display_emotion": dominant.capitalize(),
        "confidence": confidence,
        "raw_scores": raw_scores,
        "source": "opencv_fallback",
    }


def run_realtime_emotion_detection(
    duration_seconds: int = 6, frame_interval_seconds: float = 0.8
) -> Optional[Dict]:
    """
    Capture webcam frames for a short session and return latest detected emotion.
    This simulates real-time streaming in Streamlit by updating placeholder images.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Unable to access webcam. Please check camera permissions.")
        return None

    start_time = time.time()
    frame_placeholder = st.empty()
    emotion_placeholder = st.empty()

    latest = {
        "emotion": "Neutral",
        "display_emotion": "Neutral",
        "confidence": 0.5,
        "raw_scores": {},
    }
    warning_shown = False

    while (time.time() - start_time) < duration_seconds:
        success, frame = cap.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detected = detect_emotion_from_frame(frame)
        if detected.get("source") == "opencv_fallback" and not warning_shown:
            st.warning(
                "DeepFace is not installed. Using OpenCV fallback emotion detection."
            )
            warning_shown = True
        latest = detected

        frame_placeholder.image(rgb_frame, channels="RGB", caption="Live Webcam Feed")
        emotion_placeholder.info(
            f"Detected Emotion: **{detected['display_emotion']}** "
            f"| Confidence: **{detected['confidence']:.2f}**"
        )
        time.sleep(frame_interval_seconds)

    cap.release()
    return latest


def detect_emotion_from_image_bytes(image_bytes: bytes) -> Optional[Dict]:
    """
    Detect emotion from an image file represented as bytes.
    Returns a dict aligned with session state's emotion structure.
    """
    if not image_bytes:
        return None

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    return detect_emotion_from_frame(frame)
