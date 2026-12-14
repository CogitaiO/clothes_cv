import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from clothes_cv.config import get_device
from clothes_cv.data.dataset import ClothesDataset, get_transforms
from clothes_cv.models.classifier import load_model_from_checkpoint


def evaluate(
    checkpoint_path: str | Path = "checkpoints/best_model.pth",
    csv_file: str | Path = "data/val.csv",
    image_dir: str | Path = "data/images",
    output_dir: str | Path = "results",
    batch_size: int = 8,
) -> dict:
    device = get_device()
    model, classes, image_size, _ = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        fallback_classes_csv=csv_file,
    )

    dataset = ClothesDataset(
        csv_file=csv_file,
        image_dir=image_dir,
        label_columns=classes,
        transform=get_transforms(is_train=False, image_size=image_size),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    y_true = []
    y_pred = []
    confidences = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())
            confidences.extend(confs.cpu().tolist())

    label_indices = list(range(len(classes)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "checkpoint": str(checkpoint_path),
        "dataset": str(csv_file),
        "num_samples": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classes": classes,
        "confusion_matrix": cm,
        "per_class": {cls: report[cls] for cls in classes},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    misclassified = []
    for idx, (t, p, conf) in enumerate(zip(y_true, y_pred, confidences)):
        if t != p:
            misclassified.append({
                "image": dataset.data.iloc[idx]["image"],
                "true_label": classes[t],
                "pred_label": classes[p],
                "confidence": round(conf, 4),
            })

    pd.DataFrame(
        misclassified,
        columns=["image", "true_label", "pred_label", "confidence"],
    ).to_csv(out_dir / "misclassified.csv", index=False)

    print(
        f"Samples: {len(y_true)} | Accuracy: {acc:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | Misclassified: {len(misclassified)}"
    )
    print(f"Saved metrics to {out_dir / 'metrics.json'} and {out_dir / 'misclassified.csv'}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on a CSV split.")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--csv", default="data/val.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        csv_file=args.csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
