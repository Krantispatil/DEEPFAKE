import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

from cnn_model import build_model
from dataset_loader import build_dataloaders
from validate_dataset import validate_dataset


def train(
    dataset_root: str,
    epochs: int,
    batch_size: int,
    lr: float,
    model_out: str,
    arch: str,
    patience: int,
    weight_decay: float,
    label_smoothing: float,
) -> None:
    ok, report = validate_dataset(dataset_root)
    print(report)
    if not ok:
        raise ValueError("Dataset validation failed. Fix dataset issues and retry training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, sizes = build_dataloaders(dataset_root, batch_size=batch_size)
    model = build_model(arch=arch, num_classes=2, pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_acc = 0.0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        for phase in ["train", "val"]:
            is_train = phase == "train"
            model.train() if is_train else model.eval()

            running_loss, running_corrects = 0.0, 0
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(is_train):
                    with autocast(enabled=device.type == "cuda"):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                    if is_train:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).item()

            epoch_loss = running_loss / sizes[phase]
            epoch_acc = running_corrects / sizes[phase]
            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val":
                scheduler.step(epoch_acc)
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    no_improve = 0
                    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "best_val_acc": best_acc,
                            "history": history,
                            "arch": arch,
                            "class_to_idx": {"real": 0, "fake": 1},
                        },
                        model_out,
                    )
                else:
                    no_improve += 1

        if no_improve >= patience:
            print("Early stopping triggered.")
            break

    print(f"Best val accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="C:\\Users\\vivek\\Downloads\\New folder\\f4\\dataset")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--model_out", default="deepfake_model.pth")
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50", "custom"])
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    args = parser.parse_args()
    train(
        args.dataset_root,
        args.epochs,
        args.batch_size,
        args.lr,
        args.model_out,
        args.arch,
        args.patience,
        args.weight_decay,
        args.label_smoothing,
    )
