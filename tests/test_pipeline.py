import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from PIL import Image
import torch

from clothes_cv.config import TrainConfig
from clothes_cv.data.split import split_dataset
from clothes_cv.evaluate import evaluate
from clothes_cv.models.classifier import SUPPORTED_BACKBONES, ClothesModel
from clothes_cv.predict import predict_path
from clothes_cv.train import train


class TestPipeline(unittest.TestCase):
    def test_supported_backbones_and_freeze_behavior(self):
        x = torch.randn(2, 3, 224, 224)
        for backbone in SUPPORTED_BACKBONES:
            model = ClothesModel(num_classes=4, backbone=backbone, pretrained=False)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 4))

            model.train()
            self.assertFalse(model.backbone.training)
            self.assertTrue(model.head.training)

            model.set_backbone_trainable(True)
            model.train()
            self.assertTrue(model.backbone.training)
            self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

    def test_split_train_evaluate_predict_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            img_dir = root / "images"
            classes = ["coquette", "dark_academia"]
            rows = []
            for cls_idx, cls in enumerate(classes):
                (img_dir / cls).mkdir(parents=True)
                for i in range(6):
                    rel = f"{cls}/img_{i}.jpg"
                    color = (240, 180, 200) if cls_idx == 0 else (30, 30, 30)
                    Image.new("RGB", (64, 64), color=color).save(img_dir / rel)
                    rows.append({
                        "image": rel,
                        "coquette": 1 if cls_idx == 0 else 0,
                        "dark_academia": 1 if cls_idx == 1 else 0,
                    })

            labels_csv = root / "labels.csv"
            train_csv = root / "train.csv"
            val_csv = root / "val.csv"
            test_csv = root / "test.csv"
            pd.DataFrame(rows).to_csv(labels_csv, index=False)

            split_dataset(
                labels_csv=labels_csv,
                train_csv=train_csv,
                val_csv=val_csv,
                test_csv=test_csv,
                val_size=0.25,
                test_size=0.25,
                random_state=42,
            )
            self.assertTrue(train_csv.exists())
            self.assertTrue(val_csv.exists())
            self.assertTrue(test_csv.exists())
            self.assertEqual(len(pd.read_csv(train_csv)), 6)
            self.assertEqual(len(pd.read_csv(val_csv)), 3)
            self.assertEqual(len(pd.read_csv(test_csv)), 3)

            ckpt_dir = root / "checkpoints"
            config = TrainConfig(
                train_csv=str(train_csv),
                val_csv=str(val_csv),
                image_dir=str(img_dir),
                checkpoint_dir=str(ckpt_dir),
                checkpoint_name="test_model.pth",
                backbone="resnet18",
                epochs=1,
                batch_size=3,
                pretrained=False,
                seed=42,
            )
            ckpt_path = train(config)
            self.assertTrue(ckpt_path.exists())

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["classes"], classes)
            self.assertEqual(ckpt["backbone"], "resnet18")

            results_dir = root / "results"
            metrics = evaluate(
                checkpoint_path=ckpt_path,
                csv_file=test_csv,
                image_dir=img_dir,
                output_dir=results_dir,
                batch_size=2,
            )
            self.assertEqual(metrics["num_samples"], 3)
            self.assertEqual(metrics["classes"], classes)
            self.assertTrue((results_dir / "metrics.json").exists())
            self.assertTrue((results_dir / "misclassified.csv").exists())

            pred_json = results_dir / "preds.json"
            preds = predict_path(
                target=img_dir / "coquette" / "img_0.jpg",
                checkpoint_path=ckpt_path,
                classes_csv=None,
                top_k=2,
                output_json=pred_json,
            )
            self.assertEqual(len(preds), 1)
            self.assertIn(preds[0]["predicted_class"], classes)
            self.assertEqual(len(preds[0]["top_k"]), 2)
            saved_preds = json.loads(pred_json.read_text(encoding="utf-8"))
            self.assertEqual(len(saved_preds), 1)


if __name__ == "__main__":
    unittest.main()
