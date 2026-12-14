# AGENTS.md

Simple clothing-style classifier prototype (ResNet18 feature extractor). Docker is
the supported runtime; README and CLI messages are in Russian.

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
  (stratified 75/25, `random_state=42`). Paths are CWD-relative (run from repo root).
- `scripts/rename_images.py` is destructive: it renames every image under `data/images/`
  in place to `image_NNNN.ext` (type detected from magic bytes, two-phase rename).
  Never run it on data that cannot be regenerated.

## Commands and entrypoints

- Package lives under `src/clothes_cv/` (`data/`, `models/`, `train.py`, `evaluate.py`).
  Run modules via `python -m clothes_cv.<module>` from repo root (or `/clothes_cv` in Docker).
- Train: `make cv-train` → `python -m clothes_cv.train`. Hardcoded: 20 epochs, batch size 2,
  Adam lr 1e-3, CrossEntropy, saves `checkpoints/best_model.pth` on best val loss.
  Checkpoint is a dict: `epoch`, `model_state_dict`, `optimizer_state_dict`, `best_val_loss`.
- Test: `make cv-test` → `python -m unittest discover -s tests -v` (works in the cached
  image without `pytest`; `pytest` also discovers `tests/test_*.py`).
- Shell: `make cv-shell`.
- `make cv-demo` calls `python -m clothes_cv.predict`, which does not exist yet.
  `src/clothes_cv/evaluate.py` is currently an empty stub; don't treat it as an entrypoint.
- Notebooks in `jupyter/` are exploratory (class grids, sklearn baseline) and resolve
  `../data` / `../results`, so run them with CWD `jupyter/`.

## Model notes

- `ClothesModel` (`clothes_cv.models.classifier`) uses `resnet18(weights="DEFAULT")`,
  freezes the whole backbone and replaces `fc`; `train.py` re-freezes and trains only `fc`.
- Labels are the `argmax` over one-hot columns, so class order follows CSV column
  order; never hardcode class indices.
- Inputs are 224×224 with ImageNet normalization in `src/clothes_cv/data/dataset.py`.
