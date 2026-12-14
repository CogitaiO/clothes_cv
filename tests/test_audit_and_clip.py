from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
import torch

from clothes_cv.data.audit import audit_dataset
from clothes_cv.models.clip_baseline import (
    build_text_embeddings,
    compute_metrics_payload,
    save_clip_linear_probe,
)
from clothes_cv.predict import predict_path


class _DummyClipModel:
    def encode_text(self, tokens):
        batch = tokens.shape[0]
        return torch.arange(1, batch * 8 + 1, dtype=torch.float32).view(batch, 8)

    def encode_image(self, images):
        batch = images.shape[0]
        return torch.ones((batch, 8), dtype=torch.float32)


def _dummy_tokenizer(prompts):
    return torch.ones((len(prompts), 4), dtype=torch.long)


class TestAuditAndClip(unittest.TestCase):
    def test_audit_detects_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "coquette").mkdir()
            (root / "sk8").mkdir()

            img_a = root / "coquette" / "a.jpg"
            img_b = root / "coquette" / "b.jpg"
            img_c = root / "sk8" / "c.jpg"

            Image.new("RGB", (32, 32), color="pink").save(img_a)
            img_b.write_bytes(img_a.read_bytes())
            Image.new("RGB", (32, 32), color="black").save(img_c)

            report = audit_dataset(root)
            self.assertEqual(report["total"], 3)
            self.assertEqual(report["class_counts"], {"coquette": 2, "sk8": 1})
            self.assertEqual(len(report["duplicates"]), 1)
            self.assertEqual(len(report["corrupt"]), 0)

    def test_clip_text_embeddings_and_metrics_payload(self):
        classes = ["coquette", "sk8"]
        embeds = build_text_embeddings(
            classes=classes,
            model=_DummyClipModel(),
            tokenizer=_dummy_tokenizer,
            device=torch.device("cpu"),
        )
        self.assertEqual(embeds.shape, (2, 8))
        norms = np.linalg.norm(embeds, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics = compute_metrics_payload(
                name="dummy_clip",
                dataset_path="val.csv",
                classes=classes,
                image_names=["a.jpg", "b.jpg"],
                y_true=np.array([0, 1]),
                y_pred=np.array([0, 0]),
                probs=np.array([[0.9, 0.1], [0.7, 0.3]]),
                output_dir=Path(tmp_dir),
                prefix="clip_test",
            )
            self.assertEqual(metrics["accuracy"], 0.5)
            self.assertTrue((Path(tmp_dir) / "clip_test_metrics.json").exists())
            self.assertTrue((Path(tmp_dir) / "clip_test_misclassified.csv").exists())

    def test_save_and_predict_clip_linear_probe_checkpoint(self):
        clf = LogisticRegression()
        clf.fit(np.array([[1.0] * 8, [-1.0] * 8]), np.array([0, 1]))
        classes = ["coquette", "goth"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ckpt_path = save_clip_linear_probe(
                clf=clf,
                classes=classes,
                model_name="ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                checkpoint_path=root / "clip_probe.pth",
            )
            img_path = root / "sample.jpg"
            Image.new("RGB", (32, 32), color="pink").save(img_path)

            dummy_preprocess = lambda img: torch.zeros((3, 224, 224))
            with patch(
                "clothes_cv.models.clip_baseline.load_clip",
                return_value=(_DummyClipModel(), dummy_preprocess, None, torch.device("cpu")),
            ):
                results = predict_path(
                    target=img_path,
                    checkpoint_path=ckpt_path,
                    classes_csv=None,
                    top_k=2,
                )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["predicted_class"], "coquette")
            self.assertEqual(len(results[0]["top_k"]), 2)


if __name__ == "__main__":
    unittest.main()
