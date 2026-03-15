import cv2
from vision.wear_detector   import load_reference_contour
from vision.feature_extractor import extract_features
from ml.classify             import classify

def run_pipeline(source=0):
    """
    Full VisionWear AI pipeline.
    source = 0 for live webcam, or path to video file for testing.

    In real deployment:
    - Strobe Arduino fires on each rotation pulse
    - Webcam captures the strobe-frozen frame
    - This pipeline analyzes every N-th frame (every 0.5 sec is enough)
    """
    print("Loading reference blade contour...")
    reference_contour = load_reference_contour("data/reference_blade.jpg")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("ERROR: Cannot open video source.")
        return

    frame_count = 0
    analyze_every = 15  # Analyze 1 in every 15 frames (~2x per second at 30fps)

    print("VisionWear AI running. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % analyze_every != 0:
            cv2.imshow("VisionWear AI — Live Feed", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # --- Run full OpenCV analysis ---
        features, vector, edge_img, rust_mask = extract_features(frame, reference_contour)

        # --- ML classification ---
        result = classify(*vector)

        # --- Print result to terminal ---
        print(f"Frame {frame_count:05d} | "
              f"Rust: {features['rust_pct']:5.1f}% | "
              f"Wear: {features['wear_pct']:5.1f}% | "
              f"Cracks: {features['crack_count']:3d} | "
              f"→ [{result['condition']}] ({result['confidence']}% confidence)")
        print(f"  Action   : {result['action']}")
        print(f"  Material : {result['material']}\n")

        # --- Annotate frame for display ---
        color_map = {"green": (0,200,0), "orange": (0,165,255), "red": (0,0,255)}
        color = color_map[result["color"]]
        cv2.putText(frame, result["condition"], (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Rust:{features['rust_pct']}% Wear:{features['wear_pct']}% Cracks:{features['crack_count']}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        cv2.imshow("VisionWear AI — Live Feed", frame)
        cv2.imshow("Edge Detection (Cracks)", edge_img)
        cv2.imshow("Rust Mask", rust_mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_pipeline(source=0)   # 0 = default webcam
