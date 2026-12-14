import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from clothes_cv.config import IMAGE_SIZE, TrainConfig, get_device, set_seed
from clothes_cv.data.dataset import ClothesDataset, get_dataset_info, get_transforms
from clothes_cv.models.classifier import SUPPORTED_BACKBONES, ClothesModel


def build_optimizer(model: ClothesModel, config: TrainConfig) -> torch.optim.Optimizer:
    if config.unfreeze_backbone:
        param_groups = [
            {"params": model.backbone_parameters(), "lr": config.backbone_lr},
            {"params": model.head_parameters(), "lr": config.lr},
        ]
    else:
        param_groups = [{"params": model.head_parameters(), "lr": config.lr}]

    return torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)


def train(config: TrainConfig) -> Path:
    set_seed(config.seed)
    device = get_device()

    _, label_columns = get_dataset_info(config.train_csv)

    train_dataset = ClothesDataset(
        csv_file=config.train_csv,
        image_dir=config.image_dir,
        label_columns=label_columns,
        transform=get_transforms(is_train=True, image_size=IMAGE_SIZE),
    )

    val_dataset = ClothesDataset(
        csv_file=config.val_csv,
        image_dir=config.image_dir,
        label_columns=label_columns,
        transform=get_transforms(is_train=False, image_size=IMAGE_SIZE),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = ClothesModel(
        num_classes=len(label_columns),
        backbone=config.backbone,
        pretrained=config.pretrained,
        unfreeze_backbone=config.unfreeze_backbone,
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    best_val_loss = float("inf")
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / config.checkpoint_name

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        val_corr = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = loss_fn(outputs, labels)
                val_loss += loss.item()

                prediction = outputs.argmax(dim=1)
                val_corr += (prediction == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_accuracy = val_corr / val_total if val_total else 0.0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": config.backbone,
                    "classes": list(label_columns),
                    "image_size": IMAGE_SIZE,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_accuracy": val_accuracy,
                    "config": asdict(config),
                },
                checkpoint_path,
            )

        print(
            f"Epoch {epoch + 1:02d}/{config.epochs:02d}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"best_val_loss={best_val_loss:.4f}, "
            f"val_corr={val_corr}, "
            f"val_total={val_total}, "
            f"val_accuracy={val_accuracy:.4f}"
        )

    return checkpoint_path


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train clothing style classifier.")
    parser.add_argument("--train-csv", default=TrainConfig.train_csv)
    parser.add_argument("--val-csv", default=TrainConfig.val_csv)
    parser.add_argument("--image-dir", default=TrainConfig.image_dir)
    parser.add_argument("--checkpoint-dir", default=TrainConfig.checkpoint_dir)
    parser.add_argument("--checkpoint-name", default=TrainConfig.checkpoint_name)
    parser.add_argument("--backbone", default=TrainConfig.backbone, choices=SUPPORTED_BACKBONES)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--backbone-lr", type=float, default=TrainConfig.backbone_lr)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)

    args = parser.parse_args()
    return TrainConfig(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        image_dir=args.image_dir,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=args.checkpoint_name,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        unfreeze_backbone=args.unfreeze_backbone,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    )


if __name__ == "__main__":
    train(parse_args())
