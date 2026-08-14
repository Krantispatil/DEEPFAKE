from typing import List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def get_face_detector() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_and_crop_face(frame_bgr: np.ndarray, detector: cv2.CascadeClassifier) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    faces = detector.detectMultiScale(denoised, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return frame_bgr
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    return frame_bgr[y : y + h, x : x + w]


def preprocess_bgr_image(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    return eval_transform(pil_image).unsqueeze(0)


def extract_video_frames(video_path: str, step: int = 10) -> List[np.ndarray]:
    capture = cv2.VideoCapture(video_path)
    frames: List[np.ndarray] = []
    idx = 0
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    capture.release()
    return frames


def read_image(path: str) -> Optional[np.ndarray]:
    img = cv2.imread(path)
    return img
