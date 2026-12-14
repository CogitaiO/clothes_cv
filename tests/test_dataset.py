from pathlib import Path
import tempfile
import unittest

import pandas as pd
from PIL import Image
import torch

from clothes_cv.data.dataset import (
    ClothesDataset,
    get_dataset_info,
    get_transforms,
    load_image,
)


class TestDataset(unittest.TestCase):
    def test_load_image(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = Path(tmp_dir) / "sample.jpg"
            Image.new("RGB", (32, 32), color="red").save(img_path)

            image = load_image(img_path)

            self.assertIsNotNone(image)
            self.assertEqual(image.size, (32, 32))

    def test_dataset_and_transforms(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            img_dir = root / "images"
            (img_dir / "cls_a").mkdir(parents=True)
            (img_dir / "cls_b").mkdir(parents=True)

            Image.new("RGB", (64, 48), color="blue").save(img_dir / "cls_a" / "a.jpg")
            Image.new("RGB", (48, 64), color="green").save(img_dir / "cls_b" / "b.jpg")

            csv_path = root / "labels.csv"
            pd.DataFrame([
                {"image": "cls_a/a.jpg", "cls_a": 1, "cls_b": 0},
                {"image": "cls_b/b.jpg", "cls_a": 0, "cls_b": 1},
            ]).to_csv(csv_path, index=False)

            num_images, label_columns = get_dataset_info(csv_path)
            self.assertEqual(num_images, 2)
            self.assertEqual(label_columns, ["cls_a", "cls_b"])

            for is_train in (True, False):
                ds = ClothesDataset(
                    csv_file=csv_path,
                    image_dir=img_dir,
                    label_columns=label_columns,
                    transform=get_transforms(is_train=is_train),
                )
                self.assertEqual(len(ds), 2)
                tensor_0, label_0 = ds[0]
                tensor_1, label_1 = ds[1]
                self.assertEqual(tuple(tensor_0.shape), (3, 224, 224))
                self.assertEqual(tuple(tensor_1.shape), (3, 224, 224))
                self.assertEqual(label_0.dtype, torch.int64)
                self.assertEqual(label_0.item(), 0)
                self.assertEqual(label_1.item(), 1)


if __name__ == "__main__":
    unittest.main()
