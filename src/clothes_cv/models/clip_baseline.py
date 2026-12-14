import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch

from clothes_cv.config import get_device
from clothes_cv.data.dataset import get_dataset_info

DEFAULT_CLIP_MODEL = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"

STYLE_PROMPT_ALIASES = {
    "bohemian": "bohemian boho",
    "classic": "classic chic",
    "cocktail": "cocktail party dress",
    "coquette": "coquette",
    "dark_academia": "dark academia",
    "ethnic": "ethnic traditional",
    "formal": "formal business suit",
    "goth": "goth gothic",
    "light_academia": "light academia",
    "minimalist": "minimalist",
    "old_money": "old money",
    "punk": "punk rock",
    "romantic": "romantic feminine",
    "sk8": "sk8 skater streetwear",
    "streetwear": "streetwear urban",
    "y2k": "y2k 2000s",
}

PROMPT_TEMPLATES = (
    "a photo of a {style} fashion outfit",
    "a person wearing {style} style clothing",
    "a {style} aesthetic outfit look",
)


def _import_open_clip():
    try:
        import open_clip
    except ImportError as exc:
        raise RuntimeError(
            "open-clip-torch is required for CLIP baselines. "
            "Install it with: pip install open-clip-torch"
        ) from exc
    return open_clip


def load_clip(
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
    device: torch.device | None = None,
):
    open_clip = _import_open_clip()
    device = device or get_device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer, device


def extract_image_embeddings(
    csv_file: str | Path,
    image_dir: str | Path,
    classes: list[str],
    model,
    preprocess,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv_file)
    image_root = Path(image_dir)
    image_names = df["image"].tolist()
    labels = df[classes].values.argmax(axis=1).astype(np.int64)

    all_embeddings = []
    with torch.no_grad():
        for start in range(0, len(image_names), batch_size):
            batch_names = image_names[start : start + batch_size]
            tensors = []
            for name in batch_names:
                with Image.open(image_root / name) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            batch_tensor = torch.stack(tensors).to(device)
            feats = model.encode_image(batch_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embeddings.append(feats.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0), labels, image_names


def build_text_embeddings(
    classes: list[str],
    model,
    tokenizer,
    device: torch.device,
    aliases: dict[str, str] | None = None,
    templates: tuple[str, ...] = PROMPT_TEMPLATES,
) -> np.ndarray:
    alias_map = aliases or STYLE_PROMPT_ALIASES
    class_embeddings = []

    with torch.no_grad():
        for cls in classes:
            style_name = alias_map.get(cls, cls.replace("_", " "))
            prompts = [tpl.format(style=style_name) for tpl in templates]
            tokens = tokenizer(prompts).to(device)
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0)
            mean_feat = mean_feat / mean_feat.norm()
            class_embeddings.append(mean_feat.cpu().numpy())

    return np.stack(class_embeddings, axis=0)


def compute_metrics_payload(
    name: str,
    dataset_path: str | Path,
    classes: list[str],
    image_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    output_dir: Path,
    prefix: str,
) -> dict:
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

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": name,
        "dataset": str(dataset_path),
        "num_samples": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classes": classes,
        "confusion_matrix": cm,
        "per_class": {cls: report[cls] for cls in classes},
    }
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    misclassified = []
    for idx, (t, p) in enumerate(zip(y_true.tolist(), y_pred.tolist())):
        if t != p:
            misclassified.append({
                "image": image_names[idx],
                "true_label": classes[t],
                "pred_label": classes[p],
                "confidence": round(float(probs[idx, p]), 4),
            })

    pd.DataFrame(
        misclassified,
        columns=["image", "true_label", "pred_label", "confidence"],
    ).to_csv(output_dir / f"{prefix}_misclassified.csv", index=False)

    print(
        f"[{name}] Samples: {len(y_true)} | Accuracy: {acc:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | Misclassified: {len(misclassified)}"
    )
    return metrics


def run_clip_baselines(
    train_csv: str | Path = "data/train.csv",
    val_csv: str | Path = "data/val.csv",
    image_dir: str | Path = "data/images",
    output_dir: str | Path = "results",
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
    c_reg: float = 10.0,
    checkpoint_path: str | Path | None = "checkpoints/clip_linear_probe.pth",
) -> dict:
    _, classes = get_dataset_info(train_csv)
    model, preprocess, tokenizer, device = load_clip(model_name, pretrained)

    x_train, y_train, _ = extract_image_embeddings(
        train_csv, image_dir, classes, model, preprocess, device
    )
    x_val, y_val, val_names = extract_image_embeddings(
        val_csv, image_dir, classes, model, preprocess, device
    )

    out_dir = Path(output_dir)

    # 1. Zero-shot CLIP
    text_embeds = build_text_embeddings(classes, model, tokenizer, device)
    logits_zs = (x_val @ text_embeds.T) * 100.0
    probs_zs = torch.softmax(torch.from_numpy(logits_zs), dim=1).numpy()
    pred_zs = probs_zs.argmax(axis=1)
    zs_metrics = compute_metrics_payload(
        name=f"clip_{model_name}_zeroshot",
        dataset_path=val_csv,
        classes=classes,
        image_names=val_names,
        y_true=y_val,
        y_pred=pred_zs,
        probs=probs_zs,
        output_dir=out_dir,
        prefix="clip_zeroshot",
    )

    # 2. Linear Probe (LogisticRegression over frozen CLIP image embeddings)
    clf = LogisticRegression(
        C=c_reg,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(x_train, y_train)
    probs_lp = clf.predict_proba(x_val)
    pred_lp = clf.predict(x_val)
    lp_metrics = compute_metrics_payload(
        name=f"clip_{model_name}_linear_probe",
        dataset_path=val_csv,
        classes=classes,
        image_names=val_names,
        y_true=y_val,
        y_pred=pred_lp,
        probs=probs_lp,
        output_dir=out_dir,
        prefix="clip_linear_probe",
    )

    if checkpoint_path:
        save_clip_linear_probe(
            clf=clf,
            classes=classes,
            model_name=model_name,
            pretrained=pretrained,
            checkpoint_path=checkpoint_path,
        )

    return {"zero_shot": zs_metrics, "linear_probe": lp_metrics}


def save_clip_linear_probe(
    clf: LogisticRegression,
    classes: list[str],
    model_name: str,
    pretrained: str,
    checkpoint_path: str | Path,
) -> Path:
    out = Path(checkpoint_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "clip_linear_probe",
            "classes": list(classes),
            "clip_model": model_name,
            "clip_pretrained": pretrained,
            "coef": clf.coef_.astype(np.float32),
            "intercept": clf.intercept_.astype(np.float32),
        },
        out,
    )
    print(f"Saved CLIP linear probe checkpoint to {out}")
    return out


def predict_with_clip_checkpoint(
    image_paths: list[Path],
    checkpoint: dict,
    device: torch.device,
    top_k: int = 5,
) -> list[dict]:
    model, preprocess, _, device = load_clip(
        model_name=checkpoint["clip_model"],
        pretrained=checkpoint["clip_pretrained"],
        device=device,
    )
    classes = list(checkpoint["classes"])
    coef = torch.from_numpy(checkpoint["coef"]).to(device=device, dtype=torch.float32)
    intercept = torch.from_numpy(checkpoint["intercept"]).to(device=device, dtype=torch.float32)

    k = min(top_k, len(classes))
    results = []
    with torch.no_grad():
        for img_path in image_paths:
            with Image.open(img_path) as img:
                tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = (feats.float() @ coef.T + intercept).squeeze(0)
            if coef.shape[0] == 1 and len(classes) == 2:
                p1 = torch.sigmoid(logits.squeeze())
                probs = torch.stack([1.0 - p1, p1])
            else:
                probs = torch.softmax(logits, dim=0)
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
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Run CLIP zero-shot and linear-probe baselines.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--val-csv", default="data/val.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--clip-pretrained", default=DEFAULT_CLIP_PRETRAINED)
    parser.add_argument("--c-reg", type=float, default=10.0)
    parser.add_argument("--checkpoint", default="checkpoints/clip_linear_probe.pth")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_clip_baselines(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        c_reg=args.c_reg,
        checkpoint_path=args.checkpoint,
    )
