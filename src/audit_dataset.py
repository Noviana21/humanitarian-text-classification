from datasets import load_dataset
import pandas as pd

print("Memuat HumAID-all...")

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

for split_name, split_data in dataset.items():

    df = split_data.to_pandas()

    print(f"\n{'=' * 50}")
    print(f"AUDIT DATASET: {split_name.upper()}")
    print(f"{'=' * 50}")

    print("Jumlah data:", len(df))

    # missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # teks kosong
    empty_text = (
        df["tweet_text"]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    print("\nJumlah teks kosong:", empty_text)

    # duplikasi teks
    duplicate_text = df["tweet_text"].duplicated().sum()

    print("Jumlah tweet duplikat:", duplicate_text)

    # duplikasi pasangan teks dan label
    duplicate_pair = df.duplicated(
        subset=["tweet_text", "class_label"]
    ).sum()

    print("Duplikasi teks dan label:", duplicate_pair)

    # label kosong
    print(
        "Jumlah label kosong:",
        df["class_label"].isnull().sum()
    )

    # memeriksa duplikasi tweet antar-split
    train_texts = set(dataset["train"]["tweet_text"])
    validation_texts = set(dataset["validation"]["tweet_text"])
    test_texts = set(dataset["test"]["tweet_text"])

    print("\n" + "=" * 50)
    print("DUPLIKASI ANTAR-SPLIT")
    print("=" * 50)

    print(
        "Train dan Validation:",
        len(train_texts & validation_texts)
    )

    print(
        "Train dan Test:",
        len(train_texts & test_texts)
    )

    print(
        "Validation dan Test:",
        len(validation_texts & test_texts)
    )

import pandas as pd

train_df = dataset["train"].to_pandas()
validation_df = dataset["validation"].to_pandas()

# mencari tweet yang muncul di train dan validation
overlap = train_df.merge(
    validation_df,
    on="tweet_text",
    how="inner",
    suffixes=("_train", "_validation")
)

print("\n=== DETAIL DUPLIKASI TRAIN-VALIDATION ===")

for _, row in overlap.iterrows():
    print("\nTweet:", row["tweet_text"])
    print("Label train:", row["class_label_train"])
    print("Label validation:", row["class_label_validation"])