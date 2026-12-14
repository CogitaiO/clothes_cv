import argparse
import json
from pathlib import Path

from clothes_cv.config import TrainConfig
from clothes_cv.evaluate import evaluate
from clothes_cv.models.clip_baseline import run_clip_baselines
from clothes_cv.train import train


def run_benchmark(
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    image_dir: str = "data/images",
    output_dir: str = "results/benchmark",
    epochs: int = 20,
    batch_size: int = 8,
    include_clip: bool = True,
) -> list[dict]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
        metrics = evaluate(
            checkpoint_path=ckpt_path,
            csv_file=val_csv,
            image_dir=image_dir,
            output_dir=out_dir / name,
            batch_size=batch_size,
        )
        summary.append({
            "name": name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "confusion_matrix": metrics["confusion_matrix"],
        })

    if include_clip:
        try:
            print("\n=== Running CLIP baselines ===")
            clip_res = run_clip_baselines(
                train_csv=train_csv,
                val_csv=val_csv,
                image_dir=image_dir,
                output_dir=out_dir / "clip",
            )
            for key in ("zero_shot", "linear_probe"):
                m = clip_res[key]
                summary.append({
                    "name": m["model"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "confusion_matrix": m["confusion_matrix"],
                })
        except RuntimeError as exc:
            print(f"Skipping CLIP baselines: {exc}")

    (out_dir / "benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Benchmark Summary ===")
    for row in summary:
        print(
            f"{row['name']:<32} acc={row['accuracy']:.4f}  "
            f"macro_f1={row['macro_f1']:.4f}  weighted_f1={row['weighted_f1']:.4f}"
        )

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark ResNet18, ConvNeXt, and CLIP baselines.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--val-csv", default="data/val.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--output-dir", default="results/benchmark")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-clip", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        include_clip=not args.no_clip,
    )
