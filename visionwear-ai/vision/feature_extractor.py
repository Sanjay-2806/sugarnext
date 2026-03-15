from vision.preprocess    import preprocess, threshold
from vision.crack_detector import detect_cracks
from vision.rust_detector  import detect_rust
from vision.wear_detector  import measure_wear

def extract_features(frame, reference_contour):
    """
    Run full OpenCV pipeline on one frame.
    Returns a feature dict AND feature vector for ML input.

    Feature vector: [rust_pct, wear_pct, crack_count, crack_area]
    """
    blur = preprocess(frame)

    crack_count, crack_area, edge_img = detect_cracks(blur)
    rust_pct, rust_mask               = detect_rust(frame)
    wear_pct, match_score             = measure_wear(blur, reference_contour)

    features = {
        "rust_pct":    rust_pct,
        "wear_pct":    wear_pct,
        "crack_count": crack_count,
        "crack_area":  crack_area,
        "match_score": match_score,
    }

    vector = [rust_pct, wear_pct, crack_count, crack_area]

    return features, vector, edge_img, rust_mask
