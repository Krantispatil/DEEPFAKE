import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from ml.cnn_model import build_model
from ml.dataset_loader import build_dataloaders


def evaluate(dataset_root: str, model_path: str, batch_size: int, arch: str, out_dir: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, _ = build_dataloaders(dataset_root, batch_size=batch_size)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        arch = checkpoint.get("arch", arch)
    model = build_model(arch=arch, num_classes=2, pretrained=False).to(device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    history = checkpoint.get("history", {}) if isinstance(checkpoint, dict) else {}
    model.load_state_dict(state_dict)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in dataloaders["test"]:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["REAL", "DEEPFAKE"], yticklabels=["REAL", "DEEPFAKE"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png")
    plt.close()

    if history:
        epochs = np.arange(1, len(history.get("train_loss", [])) + 1)
        plt.figure(figsize=(7, 5))
        plt.plot(epochs, history["train_loss"], label="Train Loss")
        plt.plot(epochs, history["val_loss"], label="Val Loss")
        plt.title("Loss Graph")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "loss_graph.png")
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.plot(epochs, history["train_acc"], label="Train Accuracy")
        plt.plot(epochs, history["val_acc"], label="Val Accuracy")
        plt.title("Accuracy Graph")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "accuracy_graph.png")
        plt.close()

    report = classification_report(y_true, y_pred, target_names=["REAL", "DEEPFAKE"])
    (out / "metrics_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="dataset")
    parser.add_argument("--model_path", default="deepfake_model.pth")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50", "custom"])
    parser.add_argument("--out_dir", default="artifacts")
    args = parser.parse_args()
    evaluate(args.dataset_root, args.model_path, args.batch_size, args.arch, args.out_dir)
