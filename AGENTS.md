# AGENTS.md

Simple clothing-style classifier prototype (ResNet18 / ConvNeXt / EfficientNet + CLIP).
Docker is the supported runtime; README and CLI messages are in Russian.

## Environment

- `Dockerfile` pins Python 3.14; runtime deps are in `requirements.txt` (torch 2.14,
  torchvision 0.29, open-clip-torch 4.3.0) and `pyproject.toml`.
- `make env-up` starts `cv` using the existing `clothes_cv-cv:latest` image without
  rebuilding. Only use `make env-build` (`docker compose up -d --build`) when
  `requirements.txt` or `Dockerfile` changes (note: `registry-1.docker.io` can fail
  TLS verification in this environment without proxy/VPN).
- `docker-compose.yaml` uses `network_mode: host` (bridge networking drops pip/HF
  downloads here), sets `PYTHONPATH=/clothes_cv/src`, and mounts `src/`, `tests/`,
  `scripts/`, `pyproject.toml`, `data/`, `checkpoints/`, `results/`, `input/`.
- One-off command without starting the service:
  `docker compose run --rm --no-deps cv python ...`.
- The local `.venv/` is broken (symlinks to missing `/usr/bin/python3.14`; host Python
  is 3.15). Use Docker; don't trust `.venv/bin/python`.

## Data pipeline (all `data/` contents are gitignored)

- Source of truth: `data/images/<class_name>/`; directory name is the class.
  Current classes (15, 639 unique images): `bohemian`, `classic`, `cocktail`,
  `coquette`, `dark_academia`, `ethnic`, `formal`, `goth`, `light_academia`,
  `minimalist`, `old_money`, `punk`, `romantic`, `streetwear`, `y2k`
  (merged from Roboflow multiclass + single-label COCO, deduplicated by SHA-256 and
  `dhash`; original 39 flat-lay collages backed up in `data/images_collages_backup/`).
- `python -m clothes_cv.data.import_roboflow <zip>` imports deduplicated base images
  from a Roboflow multiclass zip archive.
- `python -m clothes_cv.data.import_coco_single_label <zip>` imports single-label images
  from a Roboflow COCO zip archive (maps `gothic` → `goth`, skips multi-label rows).
- `python -m clothes_cv.data.audit` checks class counts, SHA-256 duplicates, and corrupt files.
- `python -m clothes_cv.data.generate_labels` → `data/labels.csv`: `image`
  (class-relative path) plus one one-hot column per class, sorted alphabetically.
- `python -m clothes_cv.data.split` → `data/train.csv` / `data/val.csv`
  (stratified 75/25, `seed=42`; pass `--test-csv data/test.csv --test-size 0.15 --val-size 0.15`
  for the 70/15/15 3-way split). Paths are CWD-relative (run from repo root).
- `scripts/rename_images.py` is destructive: it renames every image under `data/images/`
  in place to `image_NNNN.ext` (type detected from magic bytes, two-phase rename).
  Never run it on data that cannot be regenerated.

## Commands and entrypoints

- Package lives under `src/clothes_cv/` (`config.py`, `data/`, `models/`, `train.py`,
  `evaluate.py`, `predict.py`, `benchmark.py`). Run via `python -m clothes_cv.<module>`.
- Train: `make cv-train` → `python -m clothes_cv.train` (defaults in `TrainConfig`:
  `resnet18`, 20 epochs, batch size 8, AdamW lr 1e-3, frozen backbone unless
  `--unfreeze-backbone`). Saves `checkpoints/best_model.pth` with `classes`, `backbone`,
  `image_size`, `model_state_dict`, `optimizer_state_dict`, `best_val_loss`, `val_accuracy`, `config`.
- Evaluate: `make cv-eval` → `python -m clothes_cv.evaluate`, writes `results/metrics.json`
  and `results/misclassified.csv`.
- Predict: `make cv-demo IMAGE=<file>` → `python -m clothes_cv.predict /clothes_cv/input/<file>`
  (accepts a single image or directory, and supports both `torchvision` checkpoints
  and `checkpoints/clip_linear_probe.pth` via `--checkpoint`). Legacy checkpoints
  without `classes` fall back to `--classes-csv` (`data/train.csv` by default).
- CLIP baselines: `python -m clothes_cv.models.clip_baseline` (zero-shot + linear probe
  over `ViT-B-32` `laion2b_s34b_b79k`; saves `checkpoints/clip_linear_probe.pth`).
- Benchmark: `python -m clothes_cv.benchmark` runs ResNet18 (frozen/unfrozen), ConvNeXt-Tiny,
  and CLIP baselines on the same split and writes `results/benchmark/benchmark.json`.
- Test: `make cv-test` → `pytest -v` (offline, synthetic images; `unittest` also works).
- Shell: `make cv-shell`.
- Notebooks in `jupyter/` are exploratory (class grids, sklearn baseline) and resolve
  `../data` / `../results`, so run them with CWD `jupyter/`.

## Model notes

- `ClothesModel` (`clothes_cv.models.classifier`) supports `resnet18`, `convnext_tiny`,
  and `efficientnet_b0`. When `unfreeze_backbone=False`, `model.train()` keeps
  `self.backbone` in eval mode and trains only the classification head.
- Labels are the `argmax` over one-hot columns, so class order follows CSV column
  order; never hardcode class indices.
- `get_transforms(is_train=True/False)` in `src/clothes_cv/data/dataset.py` uses
  224×224 crops with ImageNet normalization (train adds mild flip/crop/jitter).
