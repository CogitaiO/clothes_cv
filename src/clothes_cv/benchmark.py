import argparse
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
import torch

from clothes_cv.config import TrainConfig
from clothes_cv.data.dataset import get_dataset_info
from clothes_cv.evaluate import evaluate
from clothes_cv.models.clip_baseline import (
    DEFAULT_CLIP_MODEL,
    DEFAULT_CLIP_PRETRAINED,
    build_text_embeddings,
    compute_metrics_payload,
    extract_image_embeddings,
    load_clip,
)
from clothes_cv.train import train


def run_benchmark(
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    test_csv: str | None = "data/test.csv",
    image_dir: str = "data/images",
    output_dir: str = "results/benchmark",
    epochs: int = 15,
    batch_size: int = 16,
    include_clip: bool = True,
) -> list[dict]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = Path(test_csv) if test_csv and Path(test_csv).exists() else None

    runs = [
        ("resnet18_frozen", "resnet18", False, 1e-3, 1e-4),
        ("resnet18_unfrozen", "resnet18", True, 1e-3, 1e-4),
        ("convnext_tiny_frozen", "convnext_tiny", False, 1e-3, 1e-4),
    ]

    summary = []
    for name, backbone, unfreeze, lr, backbone_lr in runs:
        print(f"\n=== Training {name} ===")
        ckpt_path = train(
            TrainConfig(
                train_csv=train_csv,
                val_csv=val_csv,
                image_dir=image_dir,
                checkpoint_dir=str(out_dir / "checkpoints"),
                checkpoint_name=f"{name}.pth",
                backbone=backbone,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                backbone_lr=backbone_lr,
                unfreeze_backbone=unfreeze,
            )
        )
        val_metrics = evaluate(
            checkpoint_path=ckpt_path,
            csv_file=val_csv,
            image_dir=image_dir,
            output_dir=out_dir / name / "val",
            batch_size=batch_size,
        )
        entry = {
            "name": name,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_confusion_matrix": val_metrics["confusion_matrix"],
        }
        if test_path:
            test_metrics = evaluate(
                checkpoint_path=ckpt_path,
                csv_file=test_path,
                image_dir=image_dir,
                output_dir=out_dir / name / "test",
                batch_size=batch_size,
            )
            entry["test_accuracy"] = test_metrics["accuracy"]
            entry["test_macro_f1"] = test_metrics["macro_f1"]
            entry["test_confusion_matrix"] = test_metrics["confusion_matrix"]
        summary.append(entry)

    if include_clip:
        try:
            print("\n=== Running CLIP baselines ===")
            _, classes = get_dataset_info(train_csv)
            model, preprocess, tokenizer, device = load_clip(
                DEFAULT_CLIP_MODEL, DEFAULT_CLIP_PRETRAINED
            )
            x_train, y_train, _ = extract_image_embeddings(
                train_csv, image_dir, classes, model, preprocess, device
            )
            x_val, y_val, val_names = extract_image_embeddings(
                val_csv, image_dir, classes, model, preprocess, device
            )
            text_embeds = build_text_embeddings(classes, model, tokenizer, device)

            # Zero-shot CLIP
            zs_val_probs = torch.softmax(
                torch.from_numpy((x_val @ text_embeds.T) * 100.0), dim=1
            ).numpy()
            zs_val = compute_metrics_payload(
                f"clip_{DEFAULT_CLIP_MODEL}_zeroshot",
                val_csv,
                classes,
                val_names,
                y_val,
                zs_val_probs.argmax(axis=1),
                zs_val_probs,
                out_dir / "clip" / "val",
                "clip_zeroshot",
            )
            zs_entry = {
                "name": zs_val["model"],
                "val_accuracy": zs_val["accuracy"],
                "val_macro_f1": zs_val["macro_f1"],
                "val_confusion_matrix": zs_val["confusion_matrix"],
            }

            # Linear probe CLIP
            clf = LogisticRegression(
                C=10.0, max_iter=1000, class_weight="balanced", random_state=42
            )
            clf.fit(x_train, y_train)
            lp_val_probs = clf.predict_proba(x_val)
            lp_val = compute_metrics_payload(
                f"clip_{DEFAULT_CLIP_MODEL}_linear_probe",
                val_csv,
                classes,
                val_names,
                y_val,
                clf.predict(x_val),
                lp_val_probs,
                out_dir / "clip" / "val",
                "clip_linear_probe",
            )
            lp_entry = {
                "name": lp_val["model"],
                "val_accuracy": lp_val["accuracy"],
                "val_macro_f1": lp_val["macro_f1"],
                "val_confusion_matrix": lp_val["confusion_matrix"],
            }

            if test_path:
                x_test, y_test, test_names = extract_image_embeddings(
                    test_path, image_dir, classes, model, preprocess, device
                )
                zs_test_probs = torch.softmax(
                    torch.from_numpy((x_test @ text_embeds.T) * 100.0), dim=1
                ).numpy()
                zs_test = compute_metrics_payload(
                    f"clip_{DEFAULT_CLIP_MODEL}_zeroshot",
                    test_path,
                    classes,
                    test_names,
                    y_test,
                    zs_test_probs.argmax(axis=1),
                    zs_test_probs,
                    out_dir / "clip" / "test",
                    "clip_zeroshot",
                )
                zs_entry["test_accuracy"] = zs_test["accuracy"]
                zs_entry["test_macro_f1"] = zs_test["macro_f1"]
                zs_entry["test_confusion_matrix"] = zs_test["confusion_matrix"]

                lp_test = compute_metrics_payload(
                    f"clip_{DEFAULT_CLIP_MODEL}_linear_probe",
                    test_path,
                    classes,
                    test_names,
                    y_test,
                    clf.predict(x_test),
                    clf.predict_proba(x_test),
                    out_dir / "clip" / "test",
                    "clip_linear_probe",
                )
                lp_entry["test_accuracy"] = lp_test["accuracy"]
                lp_entry["test_macro_f1"] = lp_test["macro_f1"]
                lp_entry["test_confusion_matrix"] = lp_test["confusion_matrix"]

            summary.extend([zs_entry, lp_entry])
        except RuntimeError as exc:
            print(f"Skipping CLIP baselines: {exc}")

    (out_dir / "benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Benchmark Summary ===")
    for row in summary:
        line = (
            f"{row['name']:<30} val_acc={row['val_accuracy']:.4f}  "
            f"val_f1={row['val_macro_f1']:.4f}"
        )
        if "test_accuracy" in row:
            line += f"  |  test_acc={row['test_accuracy']:.4f}  test_f1={row['test_macro_f1']:.4f}"
        print(line)

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark ResNet18, ConvNeXt, and CLIP baselines.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--val-csv", default="data/val.csv")
    parser.add_argument("--test-csv", default="data/test.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--output-dir", default="results/benchmark")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-clip", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        include_clip=not args.no_clip,
    )
