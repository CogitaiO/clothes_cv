import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image

from clothes_cv.data.import_roboflow import import_roboflow_multiclass_zip


def _make_jpg_bytes(color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="JPEG")
    return buf.getvalue()


class TestImportRoboflow(unittest.TestCase):
    def test_deduplicates_augmented_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            zpath = root / "roboflow.zip"

            img1 = _make_jpg_bytes("pink")
            img1_aug = _make_jpg_bytes("lightpink")
            img2 = _make_jpg_bytes("black")

            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr(
                    "train/_classes.csv",
                    "filename, Classic, Coquette, Goth, y2k\n"
                    "augmented_0_photo1_jpg.rf.aaa111.jpg, 0, 1, 0, 0\n"
                    "photo2_jpg.rf.bbb222.jpg, 0, 0, 1, 0\n",
                )
                zf.writestr("train/augmented_0_photo1_jpg.rf.aaa111.jpg", img1_aug)
                zf.writestr("train/photo2_jpg.rf.bbb222.jpg", img2)

                zf.writestr(
                    "valid/_classes.csv",
                    "filename, Classic, Coquette, Goth, y2k\n"
                    "photo1_jpg.rf.ccc333.jpg, 0, 1, 0, 0\n",
                )
                zf.writestr("valid/photo1_jpg.rf.ccc333.jpg", img1)

                zf.writestr(
                    "test/_classes.csv",
                    "filename, Classic, Coquette, Goth, y2k\n"
                    "augmented_1_photo2_jpg.rf.ddd444.jpg, 0, 0, 1, 0\n",
                )
                zf.writestr("test/augmented_1_photo2_jpg.rf.ddd444.jpg", img1_aug)

            out_dir = root / "images"
            report = import_roboflow_multiclass_zip(
                zip_path=zpath,
                output_images_dir=out_dir,
                backup_dir=None,
            )

            self.assertEqual(report["class_counts"], {"coquette": 1, "goth": 1})
            self.assertEqual(report["total"], 2)
            # Ensure un-augmented original img1 was preferred over img1_aug
            self.assertEqual((out_dir / "coquette" / "coquette_0001.jpg").read_bytes(), img1)


if __name__ == "__main__":
    unittest.main()
