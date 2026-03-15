import cv2
import numpy as np

def detect_cracks(blur):
    """
    Use Canny edge detection + contour analysis to find cracks on blade surface.

    Returns:
        crack_count  (int)   — number of crack-like contours detected
        crack_area   (float) — total pixel area of all cracks
        edge_image   (ndarray) — visual output for dashboard
    """
    # Canny edge detection — detects sharp discontinuities (cracks)
    edges = cv2.Canny(blur, threshold1=50, threshold2=150)

    # Dilate to connect nearby edge fragments
    kernel = np.ones((3, 3), np.uint8)
    edges  = cv2.dilate(edges, kernel, iterations=1)

    # Find contours = individual crack segments
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter: only contours large enough to be real cracks (ignore noise)
    cracks     = [c for c in contours if cv2.contourArea(c) > 10]
    crack_area = sum(cv2.contourArea(c) for c in cracks)

    return len(cracks), round(crack_area, 2), edges
