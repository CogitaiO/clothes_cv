from collections import defaultdict
from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
FOLDER_PATH = ROOT_DIR / "data" / "images"


def natural_sort_key(path: Path):
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", path.name)
    ]


def detect_image_extension(file_path: Path) -> str | None:
    try:
        with open(file_path, "rb") as f:
            header = f.read(12)
    except Exception:
        return None

    if not header:
        return None

    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    elif header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    elif header.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    elif header.startswith(b"BM"):
        return ".bmp"
    elif header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return ".webp"

    return None


def rename_images_globally(root_path: Path):
    if not root_path.exists():
        print(f"Ошибка: Папка {root_path} не найдена.")
        return

    subdirs = [p for p in root_path.rglob("*") if p.is_dir()]
    subdirs.append(root_path)
    subdirs.sort(key=natural_sort_key)

    dir_to_images: dict[Path, list[tuple[Path, str]]] = defaultdict(list)
    total_images = 0

    for directory in subdirs:
        dir_files = []
        for file in directory.iterdir():
            if not file.is_file() or file.name.startswith((".", "__temp_")):
                continue

            ext = detect_image_extension(file)
            if ext:
                dir_files.append((file, ext))

        if dir_files:
            dir_files.sort(key=lambda x: natural_sort_key(x[0]))
            dir_to_images[directory] = dir_files
            total_images += len(dir_files)

    if total_images == 0:
        print("Изображения не найдены.")
        return

    print(f"Всего найдено изображений для переименования: {total_images}")

    pad_len = max(4, len(str(total_images)))

    global_index = 1

    for directory, files in dir_to_images.items():
        start_index = global_index
        temp_renames = []

        for file_path, ext in files:
            temp_name = f"__temp_image_{global_index:0{pad_len}d}{ext}"
            temp_path = directory / temp_name
            file_path.rename(temp_path)
            temp_renames.append((temp_path, global_index, ext))
            global_index += 1

        for temp_path, idx, ext in temp_renames:
            final_name = f"image_{idx:0{pad_len}d}{ext}"
            final_path = directory / final_name
            temp_path.rename(final_path)

        end_index = global_index - 1
        print(
            f"[{directory.name}] Переименовано: {len(files)} шт. "
            f"(с image_{start_index:0{pad_len}d} по image_{end_index:0{pad_len}d})"
        )

    print("\nГлобальное переименование успешно завершено!")


if __name__ == "__main__":
    rename_images_globally(FOLDER_PATH)
