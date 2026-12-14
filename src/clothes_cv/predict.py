import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from clothes_cv.config import get_device
from clothes_cv.data.dataset import get_transforms
from clothes_cv.models.classifier import load_model_from_checkpoint
from clothes_cv.models.clip_baseline import predict_with_clip_checkpoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path does not exist: {target}")


def predict_path(
    target: str | Path,
    checkpoint_path: str | Path = "checkpoints/best_model.pth",
    classes_csv: str | Path | None = "data/train.csv",
    top_k: int = 4,
    output_json: str | Path | None = None,
) -> list[dict]:
    device = get_device()
    image_paths = collect_images(Path(target))
    if not image_paths:
        print(f"No images found in {target}")
        return []

    raw_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if raw_ckpt.get("type") == "clip_linear_probe":
        results = predict_with_clip_checkpoint(
            image_paths=image_paths,
            checkpoint=raw_ckpt,
            device=device,
            top_k=top_k,
        )
        for item in results:
            summary = ", ".join(
                f"{p['class']}={p['probability']:.2%}" for p in item["top_k"]
            )
            print(f"{item['image']}: {summary}")
    else:
        model, classes, image_size, _ = load_model_from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            fallback_classes_csv=classes_csv,
        )
        transform = get_transforms(is_train=False, image_size=image_size)
        k = min(top_k, len(classes))
        results = []

        with torch.no_grad():
            for img_path in image_paths:
                with Image.open(img_path) as img:
                    tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
                probs = torch.softmax(model(tensor), dim=1).squeeze(0)
                top_probs, top_indices = probs.topk(k)

                predictions = [
                    {"class": classes[idx.item()], "probability": round(prob.item(), 4)}
                    for prob, idx in zip(top_probs, top_indices)
                ]
                results.append({
                    "image": str(img_path),
                    "predicted_class": predictions[0]["class"],
                    "confidence": predictions[0]["probability"],
                    "top_k": predictions,
                })

                summary = ", ".join(
                    f"{p['class']}={p['probability']:.2%}" for p in predictions
                )
                print(f"{img_path}: {summary}")

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on an image or directory.")
    parser.add_argument("target", help="Path to an image file or directory of images.")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--classes-csv", default="data/train.csv")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_path(
        target=args.target,
        checkpoint_path=args.checkpoint,
        classes_csv=args.classes_csv,
        top_k=args.top_k,
        output_json=args.output,
    )
