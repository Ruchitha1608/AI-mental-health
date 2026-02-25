"""
predictor.py — Loads saved artefacts and performs prediction + SHAP explanation.

Designed to be imported once at API startup (singleton pattern via module-level state).
"""

import os
import sys
import numpy as np
import joblib
import shap

# Allow imports from project root (train.py lives there)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Paths (relative to project root, where uvicorn is started) ──────────────
MODELS_DIR = "models"


def _severity_label(score: float) -> tuple[str, int]:
    """Return (label, level 1-5) for a PHQ-9 score."""
    score = round(float(score))
    if score <= 4:
        return "Minimal", 1
    elif score <= 9:
        return "Mild", 2
    elif score <= 14:
        return "Moderate", 3
    elif score <= 19:
        return "Moderately Severe", 4
    else:
        return "Severe", 5


def _recommendation(severity: str) -> str:
    messages = {
        "Minimal": (
            "No significant depression indicators detected. "
            "Maintain healthy habits: regular sleep, exercise, and social connection."
        ),
        "Mild": (
            "Mild depression symptoms detected. "
            "Consider stress-reduction techniques (mindfulness, physical activity). "
            "Monitor your mood over the coming weeks."
        ),
        "Moderate": (
            "Moderate depression symptoms detected. "
            "We recommend speaking with a counselor or general practitioner."
        ),
        "Moderately Severe": (
            "Moderately severe symptoms detected. "
            "Please reach out to a mental health professional promptly."
        ),
        "Severe": (
            "Severe depression symptoms detected. "
            "Please consider contacting a mental health professional or helpline immediately. "
            "iCall (India): 9152987821 | Vandrevala Foundation: 1860-2662-345 | "
            "International: https://www.findahelpline.com"
        ),
    }
    return messages.get(severity, "")


class MentalHealthPredictor:
    """
    Singleton predictor loaded once at app startup.
    Call `.predict(feature_dict)` from the API endpoint.
    """

    def __init__(self) -> None:
        self.model:           object          = None
        self.scaler:          object          = None
        self.encoders:        dict            = {}
        self.feature_columns: list[str]       = []
        self.explainer:       object          = None
        self._loaded:         bool            = False

    def load(self) -> None:
        """Load all artefacts from models/ directory."""
        if self._loaded:
            return

        self.model           = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
        self.scaler          = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
        self.encoders        = joblib.load(os.path.join(MODELS_DIR, "label_encoders.joblib"))
        self.feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.joblib"))

        # Build SHAP explainer.
        # For ensemble: use the XGBoost sub-model (best for SHAP explanations).
        model_name = type(self.model).__name__
        if model_name == "WeightedEnsemble":
            # Find XGBoost or RF inside the ensemble for SHAP
            shap_model = None
            for m in self.model.models:
                if type(m).__name__ in ("XGBRegressor", "RandomForestRegressor"):
                    shap_model = m
                    break
            shap_model = shap_model or self.model.models[0]
            self.explainer = shap.TreeExplainer(shap_model)
        elif model_name in ("RandomForestRegressor", "XGBRegressor",
                            "CatBoostRegressor"):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            X_bg = np.load(os.path.join(MODELS_DIR, "X_test.npy"))[:100]
            self.explainer = shap.KernelExplainer(self.model.predict, X_bg)

        self._loaded = True
        print(f"[predictor] Loaded model: {model_name}")
        print(f"[predictor] Features ({len(self.feature_columns)}): {self.feature_columns}")

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _add_engineered_features(self, raw: dict) -> dict:
        """Compute the 5 composite features from base inputs (mirrors preprocess.py)."""
        raw["stress_index"] = (
            raw.get("burnout_score", 0) +
            raw.get("academic_or_job_stress", 0) +
            raw.get("financial_stress", 0)
        ) / 3

        raw["lifestyle_score"] = (
            (raw.get("sleep_hours", 7) / 8.0) +
            (raw.get("exercise_hours_week", 3) / 5.0) -
            (raw.get("alcohol_use_weekly", 2) / 10.0)
        )

        raw["total_screen_load"] = (
            raw.get("screen_time_hours", 0) +
            raw.get("social_media_hours", 0) +
            raw.get("gaming_hours", 0)
        )

        raw["isolation_index"] = (
            (10 - raw.get("social_support_score", 5)) +
            raw.get("social_media_hours", 0)
        ) / 2

        raw["work_life_ratio"] = raw.get("work_hours_per_week", 40) / (
            raw.get("sleep_hours", 7) * 7 + 1
        )
        return raw

    def _encode_input(self, raw: dict) -> np.ndarray:
        """
        Convert a raw feature dict → 1-D scaled numpy array
        in the same column order used during training.
        Includes engineered features computed from base inputs.
        """
        raw = self._add_engineered_features(dict(raw))
        row = {}
        categorical_cols = list(self.encoders.keys())

        for col in self.feature_columns:
            val = raw.get(col)
            if val is None:
                raise ValueError(f"Missing required feature: '{col}'")

            if col in categorical_cols:
                le = self.encoders[col]
                val_str = str(val)
                if val_str not in le.classes_:
                    val_str = le.classes_[0]
                row[col] = le.transform([val_str])[0]
            else:
                row[col] = float(val)

        X = np.array([[row[c] for c in self.feature_columns]], dtype=np.float64)
        X_scaled = self.scaler.transform(X)
        return X_scaled

    def _explain(self, X_scaled: np.ndarray) -> list[dict]:
        """
        Compute per-feature SHAP values for a single sample.
        Returns a list sorted by |shap| descending.
        """
        sv = self.explainer.shap_values(X_scaled)           # shape (1, n_features)
        if sv.ndim == 2:
            sv = sv[0]                                       # flatten to (n_features,)

        contributions = []
        for feat, val in zip(self.feature_columns, sv):
            contributions.append({
                "feature":    feat,
                "shap_value": round(float(val), 4),
                "direction":  "increases risk" if val > 0 else "decreases risk",
            })

        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions

    # ── Public API ───────────────────────────────────────────────────────────

    def predict(self, feature_dict: dict) -> dict:
        """
        Main prediction entry-point.

        Parameters
        ----------
        feature_dict : dict
            Keys match the PredictionRequest field names.

        Returns
        -------
        dict with keys:
            phq9_score, severity, severity_level,
            top_features, recommendation, disclaimer
        """
        if not self._loaded:
            self.load()

        X_scaled = self._encode_input(feature_dict)

        # Regression prediction
        raw_score = float(self.model.predict(X_scaled)[0])
        phq9_score = round(max(0.0, min(27.0, raw_score)), 1)

        severity, severity_level = _severity_label(phq9_score)
        recommendation = _recommendation(severity)
        top_features   = self._explain(X_scaled)[:10]    # top 10

        return {
            "phq9_score":    phq9_score,
            "severity":      severity,
            "severity_level": severity_level,
            "top_features":  top_features,
            "recommendation": recommendation,
            "disclaimer": (
                "This tool does not provide medical diagnosis. "
                "It is intended for informational purposes only. "
                "Please consult a qualified mental health professional for advice."
            ),
        }


# Module-level singleton
predictor = MentalHealthPredictor()
