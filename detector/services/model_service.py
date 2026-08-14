from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ml.cnn_model import build_model

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "deepfake_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakePredictor:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Train with `python -m ml.train` before serving predictions."
            )

        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        arch = checkpoint.get("arch", "efficientnet_b0") if isinstance(checkpoint, dict) else "efficientnet_b0"
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

        self.model = build_model(arch=arch, num_classes=2, pretrained=False)
        self.model.load_state_dict(state_dict)
        self.model.to(DEVICE)
        self.model.eval()
        self.softmax = nn.Softmax(dim=1)
        self.fake_threshold = 0.2

    def predict_tensor(self, tensor: torch.Tensor) -> Tuple[str, float]:
        tensor = tensor.to(DEVICE)
        with torch.no_grad():
            logits_primary = self.model(tensor)
            # Test-time augmentation: horizontal flip, average probabilities for more stable predictions.
            logits_flip = self.model(torch.flip(tensor, dims=[3]))
            probs = (self.softmax(logits_primary) + self.softmax(logits_flip)) / 2.0

        fake_prob = probs[0, 1].item()
        real_prob = probs[0, 0].item()
        label = "DEEPFAKE" if fake_prob >= self.fake_threshold else "REAL"
        confidence = fake_prob if label == "DEEPFAKE" else real_prob
        return label, round(confidence * 100, 2)


_PREDICTOR: Optional[DeepfakePredictor] = None


def get_predictor() -> DeepfakePredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = DeepfakePredictor()
    return _PREDICTOR
