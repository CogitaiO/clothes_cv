from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from clothes_cv.config import IMAGE_SIZE
from clothes_cv.data.dataset import get_dataset_info

SUPPORTED_BACKBONES = ("resnet18", "convnext_tiny", "efficientnet_b0")


class ClothesModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        unfreeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.unfreeze_backbone = unfreeze_backbone
        weights = "DEFAULT" if pretrained else None

        if backbone == "resnet18":
            self.backbone = models.resnet18(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)
        elif backbone == "convnext_tiny":
            self.backbone = models.convnext_tiny(weights=weights)
            in_features = self.backbone.classifier[2].in_features
            self.backbone.classifier[2] = nn.Linear(in_features, num_classes)
        elif backbone == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose from: {SUPPORTED_BACKBONES}"
            )

        self.set_backbone_trainable(unfreeze_backbone)

    @property
    def head(self) -> nn.Module:
        if self.backbone_name == "resnet18":
            return self.backbone.fc
        if self.backbone_name == "convnext_tiny":
            return self.backbone.classifier[2]
        if self.backbone_name == "efficientnet_b0":
            return self.backbone.classifier[1]
        raise ValueError(f"Unsupported backbone '{self.backbone_name}'")

    def set_backbone_trainable(self, enabled: bool) -> None:
        self.unfreeze_backbone = enabled
        for param in self.backbone.parameters():
            param.requires_grad = enabled
        for param in self.head.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not self.unfreeze_backbone:
            self.backbone.eval()
            self.head.train()
        return self

    def backbone_parameters(self):
        head_ids = {id(p) for p in self.head.parameters()}
        return [p for p in self.backbone.parameters() if id(p) not in head_ids]

    def head_parameters(self):
        return list(self.head.parameters())

    def forward(self, x):
        return self.backbone(x)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    fallback_classes_csv: str | Path | None = "data/train.csv",
):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    classes = checkpoint.get("classes")
    if not classes:
        if fallback_classes_csv and Path(fallback_classes_csv).exists():
            _, classes = get_dataset_info(fallback_classes_csv)
        else:
            raise ValueError(
                "Checkpoint does not contain 'classes' and no fallback CSV was found."
            )

    backbone = checkpoint.get("backbone", "resnet18")
    image_size = checkpoint.get("image_size", IMAGE_SIZE)

    model = ClothesModel(
        num_classes=len(classes),
        backbone=backbone,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, list(classes), image_size, checkpoint
