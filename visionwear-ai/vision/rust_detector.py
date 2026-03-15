import cv2
import numpy as np

def detect_rust(frame):
    """
    Use HSV color segmentation to detect rust (brown/orange regions) on blade.

    Rust appears in HSV as:
        Hue: 5–20 (orange-brown range)
        Saturation: 50–255 (fairly saturated)
        Value: 50–255 (not too dark)

    Returns:
        rust_pct   (float) — percentage of blade area that is rust
        rust_mask  (ndarray) — binary mask of rust regions for visualization
    """
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([5,  50,  50])
    upper = np.array([20, 255, 255])
    mask  = cv2.inRange(hsv, lower, upper)

    rust_pixels = np.sum(mask > 0)
    total_pixels = mask.size
    rust_pct = (rust_pixels / total_pixels) * 100

    return round(rust_pct, 2), mask
