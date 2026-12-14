# AGENTS.md

Simple clothing-style classifier prototype (ResNet18 feature extractor). Docker is
the supported runtime; README and CLI messages are in Russian.

## Environment

- `Dockerfile` pins Python 3.14; dependencies come only from `requirements.txt`
  (torch 2.14, torchvision 0.29). Don't pip-install ad hoc — edit requirements and rebuild.
- `make env-up` builds and starts the `cv` container. `make cv-train`, `make cv-shell`
  and `make cv-demo` all call `env-up` first (rebuild + exec).
- Compose mounts `src/`, `tests/`, `data/`, `checkpoints/`, `results/`, `input/`.
  Code edits in `src/` and `tests/` apply immediately inside the container;
  only `requirements.txt` or `Dockerfile` changes require `docker compose up -d --build`.
- One-off command without starting the service:
  `docker compose run --rm --no-deps cv python ...`.
- The local `.venv/` is currently broken (symlinks to missing `/usr/bin/python3.14`;
  host Python is 3.15). Recreate it or use Docker; don't trust `.venv/bin/python`.

## Data pipeline (all outputs are gitignored)

- Source of truth: `data/images/<class_name>/`; the directory name is the class.
  Current classes: coquette, dark_academia, old_money, sk8.
- `python data/generate_labels.py` → `data/labels.csv`: `image` (class-relative path)
  plus one one-hot column per class, classes sorted alphabetically.
- `python src/split_dataset.py` from repo root → `data/train.csv` / `data/val.csv`
  (stratified 75/25, `random_state=42`). Paths in these scripts are CWD-relative.
- `data/rename.py` is destructive: it renames every image under `data/images/` in
  place to `image_NNNN.ext` (type detected from magic bytes, two-phase rename).
  Never run it on data that cannot be regenerated.

## Commands and entrypoints

- Train: `make cv-train` → `python src/train.py`. Hardcoded: 20 epochs, batch size 2,
  Adam lr 1e-3, CrossEntropy, saves `checkpoints/best_model.pth` on best val loss.
  Checkpoint is a dict: `epoch`, `model_state_dict`, `optimizer_state_dict`, `best_val_loss`.
- Shell: `make cv-shell`.
- `make cv-demo` is broken: it calls `src/predict.py`, which does not exist.
  `src/evaluate.py` is currently an empty stub; don't treat it as an entrypoint.
- Notebooks in `jupyter/` are exploratory (class grids, sklearn baseline) and resolve
  `../data` / `../results`, so run them with CWD `jupyter/`.

## Import and test quirks

- `src/` modules use flat imports (`from dataset import ...`, `from model import ...`).
  Run `python src/train.py` from repo root (script dir is added to `sys.path`);
  `python -m src.train` fails with `ModuleNotFoundError: dataset`.
- There is no working test suite: pytest is not in `requirements.txt`,
  `tests/tests_dataset.py` imports `src.dataset` (fails on the bare `model` import)
  and reads a missing `data/example.jpg`. If adding tests, add pytest to requirements,
  fix the import path (conftest `sys.path` or package imports), and add fixtures.

## Model notes

- `ClothesModel` uses `resnet18(weights="DEFAULT")`, freezes the whole backbone and
  replaces `fc`; `train.py` re-freezes and trains only `fc`.
- Labels are the `argmax` over one-hot columns, so class order follows CSV column
  order; never hardcode class indices.
- Inputs are 224×224 with ImageNet normalization in `src/dataset.py`.
