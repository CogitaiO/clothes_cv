from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from clothes_cv.data.audit import audit_dataset
from clothes_cv.models.clip_baseline import build_text_embeddings, compute_metrics_payload


class _DummyClipModel:
    def encode_text(self, tokens):
        batch = tokens.shape[0]
        return torch.arange(1, batch * 8 + 1, dtype=torch.float32).view(batch, 8)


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


if __name__ == "__main__":
    unittest.main()
