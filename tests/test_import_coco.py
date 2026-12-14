import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image

from clothes_cv.data.import_coco_single_label import import_coco_single_label


def _jpg(color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="JPEG")
    return buf.getvalue()


class TestImportCoco(unittest.TestCase):
    def test_imports_single_label_maps_gothic_and_skips_multilabel(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            zpath = root / "coco.zip"
            out_dir = root / "images"
            (out_dir / "goth").mkdir(parents=True)
            existing = _jpg("black")
            (out_dir / "goth" / "goth_0001.jpg").write_bytes(existing)

            coco = {
                "categories": [
                    {"id": 1, "name": "dark academia"},
                    {"id": 2, "name": "gothic"},
                    {"id": 3, "name": "coquette"},
                ],
                "images": [
                    {"id": 1, "file_name": "a.jpg"},
                    {"id": 2, "file_name": "b.jpg"},
                    {"id": 3, "file_name": "c.jpg"},
                    {"id": 4, "file_name": "dup.jpg"},
                ],
                "annotations": [
                    # Image 1: two annotations with same class -> single label dark_academia
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10]},
                    # Image 2: two different classes -> multi-label, skipped
                    {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10]},
                    {"id": 4, "image_id": 2, "category_id": 3, "bbox": [0, 0, 10, 10]},
                    # Image 3: gothic -> mapped to goth
                    {"id": 5, "image_id": 3, "category_id": 2, "bbox": [0, 0, 10, 10]},
                    # Image 4: duplicate bytes of existing goth_0001.jpg -> skipped
                    {"id": 6, "image_id": 4, "category_id": 2, "bbox": [0, 0, 10, 10]},
                ],
            }

            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("train/_annotations.coco.json", json.dumps(coco))
                zf.writestr("train/a.jpg", _jpg("brown"))
                zf.writestr("train/b.jpg", _jpg("pink"))
                zf.writestr("train/c.jpg", _jpg("darkgray"))
                zf.writestr("train/dup.jpg", existing)

            report = import_coco_single_label(zpath, output_images_dir=out_dir, merge=True)
            self.assertEqual(report["added_counts"], {"dark_academia": 1, "goth": 1})
            self.assertEqual(report["skipped_multilabel"], 1)
            self.assertEqual(report["skipped_duplicates"], 1)


if __name__ == "__main__":
    unittest.main()
