from typing import Dict


EMOTION_SCORES = {
    "Stress": {"stress": 0.95, "fatigue": 0.7},
    "Fatigue": {"stress": 0.7, "fatigue": 0.95},
    "Neutral": {"stress": 0.45, "fatigue": 0.45},
    "Calm": {"stress": 0.15, "fatigue": 0.2},
}


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def normalize_inputs(user_inputs: Dict) -> Dict[str, float]:
    """Convert raw inputs into 0-1 normalized scores."""
    fatigue_score = clamp(float(user_inputs["fatigue_level"]) / 10.0)
    stress_score = clamp(float(user_inputs["stress_level"]) / 10.0)
    sleep_score = clamp(float(user_inputs["sleep_hours"]) / 8.0)
    hydration_score = clamp(float(user_inputs["water_intake"]) / 3.0)
    training_score = clamp(float(user_inputs["training_duration"]) / 3.0)
    soreness_score = 1.0 if user_inputs["muscle_soreness"] == "Yes" else 0.0

    return {
        "fatigue_score": fatigue_score,
        "stress_score": stress_score,
        "sleep_score": sleep_score,
        "hydration_score": hydration_score,
        "training_score": training_score,
        "soreness_score": soreness_score,
    }


def fuse_emotion_and_inputs(
    detected_emotion: str, normalized_inputs: Dict[str, float], emotion_confidence: float
) -> Dict[str, float]:
    """Blend camera emotion and manual inputs into final model scores."""
    emotion_base = EMOTION_SCORES.get(detected_emotion, EMOTION_SCORES["Neutral"])
    confidence = clamp(emotion_confidence, 0.05, 1.0)
    emotion_weight = 0.2 + (0.35 * confidence)
    hydration_inverse = clamp(1.0 - normalized_inputs["hydration_score"])
    sleep_inverse = clamp(1.0 - normalized_inputs["sleep_score"])
    recovery_strain = clamp(
        (0.45 * sleep_inverse)
        + (0.35 * hydration_inverse)
        + (0.20 * normalized_inputs["soreness_score"])
    )

    final_stress = clamp(
        (0.50 * normalized_inputs["stress_score"])
        + (0.16 * normalized_inputs["training_score"])
        + (0.14 * hydration_inverse)
        + (0.12 * recovery_strain)
        + (emotion_weight * emotion_base["stress"])
    )
    final_fatigue = clamp(
        (0.42 * normalized_inputs["fatigue_score"])
        + (0.20 * normalized_inputs["training_score"])
        + (0.16 * normalized_inputs["soreness_score"])
        + (0.12 * sleep_inverse)
        + (0.10 * hydration_inverse)
        + (emotion_weight * emotion_base["fatigue"])
    )

    return {
        "final_stress": final_stress,
        "final_fatigue": final_fatigue,
        "sleep_score": normalized_inputs["sleep_score"],
        "sleep_inverse": sleep_inverse,
        "hydration_inverse": hydration_inverse,
        "recovery_strain": recovery_strain,
    }


def calculate_risk(fused_scores: Dict[str, float], emotion_confidence: float) -> Dict:
    """Aggregate multi-factor risk from stress, fatigue and recovery burden."""
    stress_part = 0.33 * fused_scores["final_stress"]
    fatigue_part = 0.32 * fused_scores["final_fatigue"]
    sleep_part = 0.20 * fused_scores["sleep_inverse"]
    recovery_part = 0.15 * fused_scores["recovery_strain"]

    risk_score = clamp(stress_part + fatigue_part + sleep_part + recovery_part)
    confidence = clamp((0.65 * emotion_confidence) + (0.35 * (1.0 - abs(0.5 - risk_score))), 0.0, 1.0)

    if risk_score >= 0.62:
        risk_level = "High"
        recommendation = "Stop training immediately"
        color = "red"
    elif risk_score >= 0.36:
        risk_level = "Medium"
        recommendation = "Reduce intensity"
        color = "orange"
    else:
        risk_level = "Low"
        recommendation = "Continue safely"
        color = "green"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "confidence": confidence,
        "recommendation": recommendation,
        "color": color,
        "contributions": {
            "stress_contribution": stress_part,
            "fatigue_contribution": fatigue_part,
            "sleep_contribution": sleep_part,
            "recovery_contribution": recovery_part,
        },
    }


def predict_likely_injury(
    fused_scores: Dict[str, float],
    normalized_inputs: Dict[str, float],
    detected_emotion: str,
    emotion_confidence: float,
) -> Dict[str, str]:
    """
    Infer likely injury type from dominant risk drivers.
    This is a heuristic explanation layer on top of the risk score.
    """
    stress = fused_scores["final_stress"]
    fatigue = fused_scores["final_fatigue"]
    sleep_inverse = fused_scores["sleep_inverse"]
    confidence = clamp(emotion_confidence, 0.0, 1.0)
    training_score = normalized_inputs["training_score"]
    soreness_score = normalized_inputs["soreness_score"]
    hydration_inverse = fused_scores["hydration_inverse"]

    profiles = {
        "Technique-Related Sprain Risk": {
            "weights": {
                "stress": 0.58,
                "fatigue": 0.12,
                "sleep": 0.08,
                "training": 0.18,
                "soreness": 0.04,
            },
            "emotion_bonus": {"Stress": 0.18, "Fatigue": 0.00, "Neutral": 0.0, "Calm": -0.06},
            "precautions": [
                "Do a 10-minute neuromuscular warm-up and mobility drills.",
                "Lower intensity by 20% and focus on movement form.",
                "Avoid high-speed direction changes until stress settles.",
            ],
        },
        "Muscle Strain / Overuse Injury": {
            "weights": {
                "stress": 0.08,
                "fatigue": 0.50,
                "sleep": 0.06,
                "training": 0.24,
                "soreness": 0.12,
            },
            "emotion_bonus": {"Stress": -0.01, "Fatigue": 0.14, "Neutral": 0.0, "Calm": -0.05},
            "precautions": [
                "Reduce training volume and include active recovery work.",
                "Use dynamic stretching and light eccentric activation.",
                "Stop session early if soreness or fatigue increases.",
            ],
        },
        "Recovery-Related Injury Risk": {
            "weights": {
                "stress": 0.08,
                "fatigue": 0.16,
                "sleep": 0.46,
                "training": 0.08,
                "soreness": 0.06,
            },
            "emotion_bonus": {"Stress": 0.02, "Fatigue": 0.10, "Neutral": 0.0, "Calm": -0.02},
            "precautions": [
                "Prioritize 7-9 hours of sleep before next hard session.",
                "Hydrate and take a lighter recovery-focused workout day.",
                "Delay heavy load training until recovery metrics improve.",
            ],
        },
    }

    profile_scores = {}
    for injury_name, profile in profiles.items():
        weighted = (
            profile["weights"]["stress"] * stress
            + profile["weights"]["fatigue"] * fatigue
            + profile["weights"]["sleep"] * sleep_inverse
            + profile["weights"]["training"] * training_score
            + profile["weights"]["soreness"] * soreness_score
        )
        emotion_shift = confidence * profile["emotion_bonus"].get(detected_emotion, 0.0)
        hydration_shift = 0.0
        if injury_name == "Recovery-Related Injury Risk":
            hydration_shift = 0.22 * hydration_inverse
        elif injury_name == "Muscle Strain / Overuse Injury":
            hydration_shift = 0.10 * hydration_inverse
        raw_score = weighted + emotion_shift + hydration_shift
        profile_scores[injury_name] = clamp(raw_score, 0.0, 1.2)

    # Normalize scores to reduce default bias toward one injury profile.
    total_score = sum(profile_scores.values())
    if total_score > 0:
        normalized_profile_scores = {
            key: value / total_score for key, value in profile_scores.items()
        }
    else:
        normalized_profile_scores = {key: 1.0 / len(profile_scores) for key in profile_scores}

    likely_injury = max(normalized_profile_scores, key=normalized_profile_scores.get)
    top_score = normalized_profile_scores[likely_injury]
    sorted_scores = sorted(normalized_profile_scores.items(), key=lambda item: item[1], reverse=True)
    second_name, second_score = sorted_scores[1]
    margin = max(top_score - second_score, 0.0)

    dominant_factor_name, dominant_factor_value = max(
        [("stress", stress), ("fatigue", fatigue), ("sleep recovery", sleep_inverse)],
        key=lambda item: item[1],
    )
    if likely_injury == "Technique-Related Sprain Risk":
        reason = (
            f"Sprain risk is highest because stress and training load are high. "
            f"Current emotion also suggests stress, so movement control may reduce."
        )
    elif likely_injury == "Muscle Strain / Overuse Injury":
        reason = (
            f"Muscle strain risk is highest because fatigue and workload are high. "
            f"Your body may be overworked, so pushing hard now can lead to strain."
        )
    else:
        reason = (
            f"Recovery-related risk is highest because sleep/recovery and hydration are low. "
            f"Your body is not fully recovered, so injury chance increases."
        )

    reason += (
        f" Key driver: {dominant_factor_name} ({dominant_factor_value:.2f}). "
        f"Confidence gap over next injury type: {margin:.2f}."
    )

    return {
        "likely_injury": likely_injury,
        "injury_reason": reason,
        "precautions": profiles[likely_injury]["precautions"],
    }
