import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

DEFAULT_CLASS_MAP = {
    "gothic": "goth",
}


def normalize_class_name(raw_name: str, class_map: dict[str, str] | None = None) -> str:
    norm = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = class_map if class_map is not None else DEFAULT_CLASS_MAP
    return mapping.get(norm, norm)


def import_coco_single_label(
    zip_path: str | Path,
    output_images_dir: str | Path = "data/images",
    merge: bool = True,
    class_map: dict[str, str] | None = None,
) -> dict:
    archive = Path(zip_path)
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    out_root = Path(output_images_dir)
    if not merge and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Hash existing images if merging to avoid cross-dataset duplicates.
    seen_hashes: set[str] = set()
    existing_counts: dict[str, int] = defaultdict(int)
    for class_dir in out_root.iterdir():
        if class_dir.is_dir() and not class_dir.name.startswith("."):
            files = [f for f in class_dir.iterdir() if f.is_file()]
            existing_counts[class_dir.name] = len(files)
            for f in files:
                seen_hashes.add(hashlib.sha256(f.read_bytes()).hexdigest())

    added_counts: dict[str, int] = defaultdict(int)
    skipped_multilabel = 0
    skipped_unlabeled = 0
    skipped_duplicates = 0

    with zipfile.ZipFile(archive) as zf:
        available = set(zf.namelist())
        for split in ("train", "valid", "test"):
            ann_member = f"{split}/_annotations.coco.json"
            if ann_member not in available:
                continue
            coco = json.loads(zf.read(ann_member).decode("utf-8"))
            cats = {c["id"]: normalize_class_name(c["name"], class_map) for c in coco["categories"]}

            anns_by_img: dict[int, set[str]] = defaultdict(set)
            for ann in coco["annotations"]:
                anns_by_img[ann["image_id"]].add(cats[ann["category_id"]])

            for im in coco["images"]:
                labels = anns_by_img.get(im["id"], set())
                if len(labels) == 0:
                    skipped_unlabeled += 1
                    continue
                if len(labels) > 1:
                    skipped_multilabel += 1
                    continue

                cls_name = next(iter(labels))
                member = f"{split}/{im['file_name']}"
                if member not in available:
                    continue

                data = zf.read(member)
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen_hashes:
                    skipped_duplicates += 1
                    continue
                seen_hashes.add(digest)

                cls_dir = out_root / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                idx = existing_counts[cls_name] + added_counts[cls_name] + 1
                ext = Path(im["file_name"]).suffix.lower() or ".jpg"
                target = cls_dir / f"{cls_name}_coco_{idx:04d}{ext}"
                while target.exists():
                    idx += 1
                    target = cls_dir / f"{cls_name}_coco_{idx:04d}{ext}"
                target.write_bytes(data)
                added_counts[cls_name] += 1

    print("Added single-label COCO images:")
    for cls, count in sorted(added_counts.items()):
        print(f"  {cls}: +{count} (total={existing_counts[cls] + count})")
    print(
        f"Total added: {sum(added_counts.values())} | "
        f"skipped_multilabel={skipped_multilabel}, "
        f"skipped_unlabeled={skipped_unlabeled}, "
        f"skipped_duplicates={skipped_duplicates}"
    )

    return {
        "added_counts": dict(added_counts),
        "total_added": sum(added_counts.values()),
        "skipped_multilabel": skipped_multilabel,
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_duplicates": skipped_duplicates,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Import single-label images from a COCO Roboflow zip archive."
    )
    parser.add_argument("zip_path", help="Path to COCO zip archive.")
    parser.add_argument("--output-dir", default="data/images")
    parser.add_argument("--replace", action="store_true", help="Replace existing output dir instead of merging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    import_coco_single_label(
        zip_path=args.zip_path,
        output_images_dir=args.output_dir,
        merge=not args.replace,
    )
