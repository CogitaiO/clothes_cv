from pathlib import Path
import tempfile
import unittest

from PIL import Image

from clothes_cv.data.dataset import load_image


class TestDataset(unittest.TestCase):
    def test_load_image(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = Path(tmp_dir) / "sample.jpg"
            Image.new("RGB", (32, 32), color="red").save(img_path)

            with load_image(img_path) as image:
                self.assertIsNotNone(image)
                self.assertEqual(image.size, (32, 32))


if __name__ == "__main__":
    unittest.main()
