import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    labels_csv="data/labels.csv",
    train_csv="data/train.csv",
    val_csv="data/val.csv",
    test_csv=None,
    val_size=0.25,
    test_size=0.0,
    random_state=42,
):
    data = pd.read_csv(labels_csv)
    label_columns = list(data.columns[1:])
    classes = data[label_columns].idxmax(axis=1)

    if test_csv and test_size > 0.0:
        train_val_data, test_data = train_test_split(
            data,
            test_size=test_size,
            random_state=random_state,
            stratify=classes,
        )
        relative_val_size = val_size / (1.0 - test_size)
        train_val_classes = train_val_data[label_columns].idxmax(axis=1)
        train_data, val_data = train_test_split(
            train_val_data,
            test_size=relative_val_size,
            random_state=random_state,
            stratify=train_val_classes,
        )
        Path(test_csv).parent.mkdir(parents=True, exist_ok=True)
        test_data.to_csv(test_csv, index=False)
    else:
        test_data = None
        train_data, val_data = train_test_split(
            data,
            test_size=val_size,
            random_state=random_state,
            stratify=classes,
        )

    Path(train_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(val_csv).parent.mkdir(parents=True, exist_ok=True)
    train_data.to_csv(train_csv, index=False)
    val_data.to_csv(val_csv, index=False)

    print("Train:\n", train_data[label_columns].sum(), sep="")
    print("\nVal:\n", val_data[label_columns].sum(), sep="")
    if test_data is not None:
        print("\nTest:\n", test_data[label_columns].sum(), sep="")


def parse_args():
    parser = argparse.ArgumentParser(description="Split labels.csv into train/val(/test) CSVs.")
    parser.add_argument("--labels-csv", default="data/labels.csv")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--val-csv", default="data/val.csv")
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--val-size", type=float, default=0.25)
    parser.add_argument("--test-size", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        labels_csv=args.labels_csv,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
    )
