# AGENTS.md

Simple clothing-style classifier prototype (ResNet18 / ConvNeXt / EfficientNet).
Docker is the supported runtime; README and CLI messages are in Russian.

## Environment

- `Dockerfile` pins Python 3.14; runtime deps are in `requirements.txt` (torch 2.14,
  torchvision 0.29) and `pyproject.toml` (`clothes_cv` package + `pytest` dev extra).
- `make env-up` starts `cv` using the existing `clothes_cv-cv:latest` image without
  rebuilding. Only use `make env-build` (`docker compose up -d --build`) when
  `requirements.txt` or `Dockerfile` changes (note: `registry-1.docker.io` can fail
  TLS verification in this environment without proxy/VPN).
- `docker-compose.yaml` sets `PYTHONPATH=/clothes_cv/src` and mounts `src/`, `tests/`,
  `scripts/`, `pyproject.toml`, `data/`, `checkpoints/`, `results/`, `input/`.
  Edits apply immediately inside the container.
- One-off command without starting the service:
  `docker compose run --rm --no-deps cv python ...`.
- The local `.venv/` is broken (symlinks to missing `/usr/bin/python3.14`; host Python
  is 3.15). Use Docker; don't trust `.venv/bin/python`.

## Data pipeline (all `data/` contents are gitignored)

- Source of truth: `data/images/<class_name>/`; directory name is the class.
  Current classes: coquette, dark_academia, old_money, sk8.
- `python -m clothes_cv.data.generate_labels` → `data/labels.csv`: `image`
  (class-relative path) plus one one-hot column per class, sorted alphabetically.
- `python -m clothes_cv.data.split` → `data/train.csv` / `data/val.csv`
  (stratified 75/25, `seed=42`; pass `--test-csv` + `--test-size` for a 3-way split).
  Paths are CWD-relative (run from repo root).
- `scripts/rename_images.py` is destructive: it renames every image under `data/images/`
  in place to `image_NNNN.ext` (type detected from magic bytes, two-phase rename).
  Never run it on data that cannot be regenerated.

## Commands and entrypoints

- Package lives under `src/clothes_cv/` (`config.py`, `data/`, `models/`, `train.py`,
  `evaluate.py`, `predict.py`). Run modules via `python -m clothes_cv.<module>` from repo root.
- Train: `make cv-train` → `python -m clothes_cv.train` (defaults in `TrainConfig`:
  `resnet18`, 20 epochs, batch size 8, AdamW lr 1e-3, frozen backbone unless
  `--unfreeze-backbone`). Saves `checkpoints/best_model.pth` with `classes`, `backbone`,
  `image_size`, `model_state_dict`, `optimizer_state_dict`, `best_val_loss`, `val_accuracy`, `config`.
- Evaluate: `make cv-eval` → `python -m clothes_cv.evaluate`, writes `results/metrics.json`
  and `results/misclassified.csv`.
- Predict: `make cv-demo IMAGE=<file>` → `python -m clothes_cv.predict /clothes_cv/input/<file>`
  (accepts a single image or directory). Legacy checkpoints without `classes` fall back
  to `--classes-csv` (`data/train.csv` by default).
- Test: `make cv-test` → `python -m unittest discover -s tests -v` (offline, synthetic
  images with `pretrained=False`; `pytest` also discovers `tests/test_*.py`).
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
