import argparse

import torch

from ml.cnn_model import build_model
from ml.dataset_loader import build_dataloaders


def test(dataset_root: str, model_path: str, batch_size: int, arch: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, sizes = build_dataloaders(dataset_root, batch_size=batch_size)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        arch = checkpoint.get("arch", arch)
    model = build_model(arch=arch, num_classes=2, pretrained=False).to(device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    correct = 0
    with torch.no_grad():
        for inputs, labels in dataloaders["test"]:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels).item()
    acc = correct / sizes["test"]
    print(f"Test Accuracy: {acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="dataset")
    parser.add_argument("--model_path", default="deepfake_model.pth")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50", "custom"])
    args = parser.parse_args()
    test(args.dataset_root, args.model_path, args.batch_size, args.arch)
