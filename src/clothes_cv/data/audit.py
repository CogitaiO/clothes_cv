import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_dataset(images_dir: str | Path = "data/images") -> dict:
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Images directory not found: {root}")

    class_counts: dict[str, int] = {}
    by_hash: dict[str, list[Path]] = defaultdict(list)
    corrupt: list[tuple[Path, str]] = []

    for class_dir in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")):
        files = sorted(
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        class_counts[class_dir.name] = len(files)
        for f in files:
            try:
                with Image.open(f) as img:
                    img.verify()
            except Exception as exc:
                corrupt.append((f, str(exc)))
                continue
            by_hash[sha256_file(f)].append(f)

    duplicates = [paths for paths in by_hash.values() if len(paths) > 1]

    print("Class counts:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")
    print(f"Total images: {sum(class_counts.values())}")
    print(f"Exact duplicates: {len(duplicates)}")
    for group in duplicates:
        print("  DUPLICATE:", ", ".join(str(p) for p in group))
    print(f"Corrupt files: {len(corrupt)}")
    for path, err in corrupt:
        print(f"  CORRUPT: {path} ({err})")

    return {
        "class_counts": class_counts,
        "total": sum(class_counts.values()),
        "duplicates": [[str(p) for p in g] for g in duplicates],
        "corrupt": [(str(p), err) for p, err in corrupt],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Audit dataset images for counts, duplicates, and readability.")
    parser.add_argument("--image-dir", default="data/images")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    audit_dataset(args.image_dir)
