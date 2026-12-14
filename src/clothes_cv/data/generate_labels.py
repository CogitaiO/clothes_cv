import csv
import re
from pathlib import Path

IMAGES_DIR = Path("data/images")
OUTPUT_CSV = Path("data/labels.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
PREDEFINED_CLASSES = None


def natural_sort_key(filepath_str: str):
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", filepath_str)
    ]


def generate_labels_csv(images_dir: Path = IMAGES_DIR, output_csv: Path = OUTPUT_CSV):
    if not images_dir.exists():
        print(f"Ошибка: Папка {images_dir} не найдена.")
        return

    subdirs = [
        d for d in images_dir.iterdir()
        if d.is_dir() and not d.name.startswith((".", "__temp_"))
    ]

    if not subdirs:
        print("Поддиректории с классами не найдены.")
        return

    if PREDEFINED_CLASSES is not None:
        classes = PREDEFINED_CLASSES
    else:
        classes = sorted([d.name for d in subdirs])

    print(f"Классы: {classes}")

    records = []

    for directory in subdirs:
        class_name = directory.name

        if PREDEFINED_CLASSES and class_name not in classes:
            continue

        for file in directory.iterdir():
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
                rel_path = f"{class_name}/{file.name}"
                records.append((rel_path, class_name))

    if not records:
        print("Изображения не найдены.")
        return

    records.sort(key=lambda item: natural_sort_key(item[0]))

    header = ["image"] + classes

    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)

        for rel_path, img_class in records:
            row = [rel_path] + [1 if c == img_class else 0 for c in classes]
            writer.writerow(row)

    print(f"\nРазметка успешно сформирована: {output_csv.resolve()}")
    print(f"Всего строк в таблице: {len(records)}")


if __name__ == "__main__":
    generate_labels_csv()
