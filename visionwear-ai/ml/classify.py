import pickle
import numpy as np
import os

# Load trained model once at startup
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "rb") as f:
    MODEL = pickle.load(f)

# Human-readable labels and actions
LABELS = {
    0: {
        "condition": "Healthy",
        "action":    "Continue operation — no action needed",
        "color":     "green",
    },
    1: {
        "condition": "Moderate wear",
        "action":    "Schedule blade replacement at next planned maintenance stop",
        "color":     "orange",
    },
    2: {
        "condition": "CRITICAL — Replace immediately",
        "action":    "Stop machine now. Blade failure risk is HIGH.",
        "color":     "red",
    },
}

MATERIAL_SUGGESTIONS = {
    0: "Current material is performing well. No change needed.",
    1: "Consider hardened steel or chrome carbide coating for next blade.",
    2: "Switch to Stellite-coated or tungsten carbide tipped blade immediately.",
}

def classify(rust_pct, wear_pct, crack_count, crack_area):
    """
    Given OpenCV feature vector, return condition label + recommended action.
    """
    vector = np.array([[rust_pct, wear_pct, crack_count, crack_area]])
    label  = MODEL.predict(vector)[0]
    proba  = MODEL.predict_proba(vector)[0]
    confidence = round(max(proba) * 100, 1)

    result = LABELS[label].copy()
    result["label"]      = int(label)
    result["confidence"] = confidence
    result["material"]   = MATERIAL_SUGGESTIONS[label]

    return result
