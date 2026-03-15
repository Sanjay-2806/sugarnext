import cv2
import numpy as np

def preprocess(frame):
    """
    Convert raw webcam frame into clean grayscale image ready for analysis.
    Steps: resize → grayscale → gaussian blur (removes noise)
    """
    frame = cv2.resize(frame, (640, 480))
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur

def threshold(blur):
    """Binary threshold to isolate blade shape from background."""
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    return thresh
