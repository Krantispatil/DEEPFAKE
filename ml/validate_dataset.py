import argparse
from pathlib import Path
from typing import Dict, List, Tuple

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
CLASSES = ("real", "fake")


def _count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)


def validate_dataset(dataset_root: str, min_train_per_class: int = 50, imbalance_ratio_warn: float = 2.5) -> Tuple[bool, str]:
    root = Path(dataset_root)
    errors: List[str] = []
    warnings: List[str] = []
    counts: Dict[str, Dict[str, int]] = {}

    if not root.exists():
        return False, f"[ERROR] Dataset root not found: {root}"

    for split in SPLITS:
        counts[split] = {}
        split_dir = root / split
        if not split_dir.exists():
            errors.append(f"Missing split folder: {split_dir}")
            continue
        for cls in CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                errors.append(f"Missing class folder: {cls_dir}")
                counts[split][cls] = 0
                continue
            counts[split][cls] = _count_images(cls_dir)
            if counts[split][cls] == 0:
                errors.append(f"No images found in: {cls_dir}")

    if not errors:
        train_real = counts["train"]["real"]
        train_fake = counts["train"]["fake"]
        if train_real < min_train_per_class or train_fake < min_train_per_class:
            warnings.append(
                f"Low training data: train/real={train_real}, train/fake={train_fake}. "
                f"Recommended at least {min_train_per_class} images per class."
            )

        for split in SPLITS:
            real_n = counts[split]["real"]
            fake_n = counts[split]["fake"]
            larger = max(real_n, fake_n)
            smaller = max(min(real_n, fake_n), 1)
            ratio = larger / smaller
            if ratio > imbalance_ratio_warn:
                warnings.append(
                    f"Class imbalance in {split}: real={real_n}, fake={fake_n}, ratio={ratio:.2f}. "
                    "Consider balancing for better F1."
                )

    lines: List[str] = []
    lines.append("Dataset validation summary")
    lines.append("==========================")
    for split in SPLITS:
        real_n = counts.get(split, {}).get("real", 0)
        fake_n = counts.get(split, {}).get("fake", 0)
        lines.append(f"- {split}: real={real_n}, fake={fake_n}, total={real_n + fake_n}")

    if warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend([f"- {w}" for w in warnings])

    if errors:
        lines.append("")
        lines.append("Errors:")
        lines.extend([f"- {e}" for e in errors])
        return False, "\n".join(lines)

    lines.append("")
    lines.append("Status: OK")
    return True, "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="dataset")
    parser.add_argument("--min_train_per_class", type=int, default=50)
    parser.add_argument("--imbalance_ratio_warn", type=float, default=2.5)
    args = parser.parse_args()

    ok, report = validate_dataset(
        args.dataset_root,
        min_train_per_class=args.min_train_per_class,
        imbalance_ratio_warn=args.imbalance_ratio_warn,
    )
    print(report)
    if not ok:
        raise SystemExit(1)
