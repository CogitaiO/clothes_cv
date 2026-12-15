# clothes_cv

Clothing style classification prototype. Classifies outfit photos into 15 aesthetic styles.

## Models

- CLIP ViT-B-32 linear probe (best)
- ResNet18 (frozen and fine-tuned), ConvNeXt-Tiny, EfficientNet-B0
- CLIP ViT-B-32 zero-shot baseline

## Environment

Docker is the main runtime (Python 3.14, torch 2.14).

```bash
make env-up      # start container from existing image
make env-build   # rebuild image after requirements.txt changes
make cv-shell    # open shell in container
make cv-test     # run pytest
```

One-off commands:

```bash
docker compose run --rm --no-deps cv python -m clothes_cv.train
```

## Data

Images are not in git. Expected layout:

```
data/images/<class_name>/*.jpg
```

Current classes: bohemian, classic, cocktail, coquette, dark_academia, ethnic, formal, goth, light_academia, minimalist, old_money, punk, romantic, streetwear, y2k.

Prepare labels and splits:

```bash
python -m clothes_cv.data.audit
python -m clothes_cv.data.generate_labels
python -m clothes_cv.data.split --val-size 0.15 --test-csv data/test.csv --test-size 0.15
```

Import scripts:

- `python -m clothes_cv.data.import_roboflow <zip>` for Roboflow multiclass archives
- `python -m clothes_cv.data.import_coco_single_label <zip>` for COCO archives (single-label rows only)

## Training and evaluation

```bash
python -m clothes_cv.train                  # ResNet18, frozen backbone, 20 epochs
python -m clothes_cv.train --unfreeze-backbone
python -m clothes_cv.evaluate               # writes results/metrics.json and results/misclassified.csv
python -m clothes_cv.benchmark              # compare all models, writes results/benchmark/benchmark.json
python -m clothes_cv.models.clip_baseline   # CLIP zero-shot + linear probe, saves checkpoints/clip_linear_probe.pth
```

## Inference

```bash
python -m clothes_cv.predict input/photo.jpg --checkpoint checkpoints/clip_linear_probe.pth --top-k 5
```

Accepts a file or directory. Works with torchvision checkpoints and CLIP linear probe checkpoints.

## Results (15 classes, 639 images: train 447, val 96, test 96)

| Model | Val accuracy | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| CLIP ViT-B-32 linear probe | 0.8333 | 0.8438 | 0.8133 |
| ConvNeXt-Tiny frozen | 0.6667 | 0.7083 | 0.6173 |
| ResNet18 fine-tuned | 0.6979 | 0.6667 | 0.5147 |
| ResNet18 frozen | 0.6458 | 0.6458 | 0.5224 |
| CLIP ViT-B-32 zero-shot | 0.4896 | 0.4792 | 0.3902 |

## Layout

```
src/clothes_cv/      package code
scripts/             dataset maintenance scripts
tests/               pytest suite
data/                images and CSV splits (gitignored)
checkpoints/         model weights (gitignored)
results/             metrics and reports (gitignored)
input/               inference inputs (gitignored)
```
