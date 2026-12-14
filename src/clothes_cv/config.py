from dataclasses import dataclass
import random

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


@dataclass
class TrainConfig:
    train_csv: str = "data/train.csv"
    val_csv: str = "data/val.csv"
    image_dir: str = "data/images"
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "best_model.pth"
    backbone: str = "resnet18"
    epochs: int = 20
    batch_size: int = 8
    lr: float = 1e-3
    backbone_lr: float = 1e-4
    weight_decay: float = 1e-4
    unfreeze_backbone: bool = False
    pretrained: bool = True
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
