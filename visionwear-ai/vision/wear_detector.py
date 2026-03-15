import cv2
import numpy as np

def load_reference_contour(reference_path="data/reference_blade.jpg"):
    """
    Load a photo of a HEALTHY blade and extract its contour as the reference shape.
    This is the 'ideal' blade we compare against.
    """
    ref = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise FileNotFoundError(f"Reference blade image not found: {reference_path}")
    _, thresh = cv2.threshold(ref, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea)

def measure_wear(blur, reference_contour):
    """
    Compare current blade shape to the healthy reference shape.
    Uses cv2.matchShapes (Hu moment invariants) — returns 0 for perfect match.

    Returns:
        wear_pct  (float) — 0 = no wear, 100 = completely deformed
        match_score (float) — raw matchShapes score
    """
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 100.0, 999.0

    blade       = max(contours, key=cv2.contourArea)
    match_score = cv2.matchShapes(reference_contour, blade, cv2.CONTOURS_MATCH_I1, 0)
    wear_pct    = min(match_score * 500, 100.0)  # Scale to 0–100%

    return round(wear_pct, 2), round(match_score, 4)
