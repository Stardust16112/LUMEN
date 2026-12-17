from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lumen_rf.joblib"
_bundle = None


def predict_planet_probability(features):
    """Takes the dict from extract_features(); returns a number between 0 and 1."""
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    X = pd.DataFrame([features])[_bundle["features"]]
    return float(_bundle["model"].predict_proba(X)[0, 1])