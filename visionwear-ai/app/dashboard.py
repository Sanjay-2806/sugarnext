import sys
import os

# Ensure project root is in Python path (so vision/ml packages resolve)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, render_template, Response, jsonify
import cv2
import threading
from vision.wear_detector     import load_reference_contour
from vision.feature_extractor import extract_features
from ml.classify               import classify

app = Flask(__name__)

reference_contour = None
cap               = None

latest_result   = {}
latest_features = {}
lock            = threading.Lock()

def init_camera():
    """Initialize camera and reference contour. Gracefully handles missing resources."""
    global reference_contour, cap
    try:
        reference_contour = load_reference_contour("data/reference_blade.jpg")
        print("[VisionWear] Reference blade loaded successfully.")
    except FileNotFoundError as e:
        print(f"[VisionWear] WARNING: {e}")
        print("[VisionWear] Dashboard will run without live analysis.")
        reference_contour = None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[VisionWear] WARNING: No webcam detected. Video feed disabled.")
        cap = None

def analysis_thread():
    global latest_result, latest_features
    if cap is None or reference_contour is None:
        return
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame_count += 1
        if frame_count % 15 != 0:
            continue
        features, vector, _, _ = extract_features(frame, reference_contour)
        result                 = classify(*vector)
        with lock:
            latest_result   = result
            latest_features = features

def generate_frames():
    if cap is None:
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        with lock:
            if latest_result:
                color_map = {"green": (0,200,0), "orange": (0,165,255), "red": (0,0,255)}
                c = color_map.get(latest_result.get("color", "green"), (0,200,0))
                cv2.putText(frame, latest_result.get("condition", ""), (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    with lock:
        return jsonify({**latest_result, **latest_features})

# Initialize on import
init_camera()
if cap is not None and reference_contour is not None:
    threading.Thread(target=analysis_thread, daemon=True).start()

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
