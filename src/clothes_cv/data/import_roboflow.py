import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import shutil
import zipfile

AUGMENTED_PREFIX_RE = re.compile(r"^augmented_\d+_")
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]+\.[A-Za-z0-9]+$")


def extract_base_key(filename: str) -> tuple[bool, str]:
    is_augmented = bool(AUGMENTED_PREFIX_RE.match(filename))
    stem = AUGMENTED_PREFIX_RE.sub("", filename)
    stem = ROBOFLOW_HASH_RE.sub("", stem)
    return is_augmented, stem


def import_roboflow_multiclass_zip(
    zip_path: str | Path,
    output_images_dir: str | Path = "data/images",
    backup_dir: str | Path | None = "data/images_collages_backup",
    clean_output: bool = True,
) -> dict:
    archive = Path(zip_path)
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    out_root = Path(output_images_dir)
    if clean_output and out_root.exists():
        if backup_dir:
            backup_path = Path(backup_dir)
            if backup_path.exists():
                shutil.rmtree(backup_path)
            shutil.move(str(out_root), str(backup_path))
        else:
            shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Group members by (class_name, base_stem) to prevent augmented_* leakage.
    groups: dict[tuple[str, str], list[tuple[bool, str]]] = {}

    with zipfile.ZipFile(archive) as zf:
        available_names = set(zf.namelist())
        for split in ("train", "valid", "test"):
            csv_member = f"{split}/_classes.csv"
            if csv_member not in available_names:
                continue
            raw_csv = zf.read(csv_member).decode("utf-8")
            reader = csv.DictReader(io.StringIO(raw_csv))
            if not reader.fieldnames:
                continue
            class_cols = [c.strip() for c in reader.fieldnames if c.strip() != "filename"]

            for row in reader:
                clean = {k.strip(): v.strip() for k, v in row.items()}
                filename = clean["filename"]
                active = [c for c in class_cols if clean[c] == "1"]
                if len(active) != 1:
                    continue
                cls_name = active[0].lower().replace(" ", "_")
                is_aug, base_stem = extract_base_key(filename)
                member = f"{split}/{filename}"
                if member in available_names:
                    groups.setdefault((cls_name, base_stem), []).append((is_aug, member))

        seen_hashes: set[str] = set()
        class_counts: dict[str, int] = {}
        skipped_duplicates = 0

        for (cls_name, _), candidates in sorted(groups.items()):
            # Prefer un-augmented original over augmented_* copies
            candidates.sort(key=lambda item: (item[0], item[1]))
            chosen_member = candidates[0][1]
            data = zf.read(chosen_member)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes.add(digest)

            cls_dir = out_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            idx = class_counts.get(cls_name, 0) + 1
            class_counts[cls_name] = idx
            ext = Path(chosen_member).suffix.lower() or ".jpg"
            (cls_dir / f"{cls_name}_{idx:04d}{ext}").write_bytes(data)

    print("Imported unique base images per class:")
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls}: {count}")
    print(f"Total imported: {sum(class_counts.values())} (skipped exact duplicates: {skipped_duplicates})")

    return {
        "class_counts": class_counts,
        "total": sum(class_counts.values()),
        "skipped_duplicates": skipped_duplicates,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Import deduplicated base images from a Roboflow multiclass zip archive."
    )
    parser.add_argument("zip_path", help="Path to Roboflow multiclass zip archive.")
    parser.add_argument("--output-dir", default="data/images")
    parser.add_argument("--backup-dir", default="data/images_collages_backup")
    parser.add_argument("--no-clean", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    import_roboflow_multiclass_zip(
        zip_path=args.zip_path,
        output_images_dir=args.output_dir,
        backup_dir=args.backup_dir,
        clean_output=not args.no_clean,
    )
