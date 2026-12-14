from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from clothes_cv.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_transforms(is_train: bool = False, image_size: int = IMAGE_SIZE):
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


transform = get_transforms(is_train=False)


class ClothesDataset:
    def __init__(self, csv_file, image_dir, label_columns, transform=None):
        self.csv_file = csv_file
        self.image_dir = Path(image_dir)
        self.data = pd.read_csv(csv_file)
        self.label_columns = list(label_columns)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_name = row["image"]

        labels = torch.tensor(
            row[self.label_columns].values.argmax(),
            dtype=torch.long,
        )

        image_path = self.image_dir / image_name
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, labels


def load_image(path):
    with Image.open(path) as img:
        return img.copy()


def get_dataset_info(csv_file):
    data = pd.read_csv(csv_file)
    num_images = len(data)
    label_columns = list(data.columns[1:])
    return num_images, label_columns
