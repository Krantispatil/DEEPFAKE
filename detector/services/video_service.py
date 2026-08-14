from typing import Tuple

from .model_service import get_predictor
from .preprocessing import detect_and_crop_face, extract_video_frames, get_face_detector, preprocess_bgr_image


def predict_video(video_path: str) -> Tuple[str, float]:
    detector = get_face_detector()
    frames = extract_video_frames(video_path, step=10)
    if not frames:
        return "REAL", 50.0

    fake_score_sum = 0.0
    real_score_sum = 0.0
    predictor = get_predictor()
    for frame in frames:
        face = detect_and_crop_face(frame, detector)
        tensor = preprocess_bgr_image(face)
        label, confidence = predictor.predict_tensor(tensor)
        score = confidence / 100.0
        if label == "DEEPFAKE":
            fake_score_sum += score
            real_score_sum += 1.0 - score
        else:
            real_score_sum += score
            fake_score_sum += 1.0 - score

    total = max(real_score_sum + fake_score_sum, 1e-8)
    fake_prob = fake_score_sum / total
    real_prob = real_score_sum / total
    if fake_prob >= real_prob:
        return "DEEPFAKE", round(fake_prob * 100, 2)
    return "REAL", round(real_prob * 100, 2)
