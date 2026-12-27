from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
import json

# KONFIGURASI
MAX_LENGTH = 128

DATA_FILES = {
    "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
    "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
}

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MEMUAT DATASET
print("Memuat dataset HumAID-all...")

dataset = load_dataset(
    "parquet",
    data_files=DATA_FILES
)

# LABEL ENCODING
labels = sorted(
    set(dataset["train"]["class_label"])
)

label2id = {
    label: idx
    for idx, label in enumerate(labels)
}

id2label = {
    idx: label
    for label, idx in label2id.items()
}

print("\n=== LABEL MAPPING ===")

for label, idx in label2id.items():
    print(f"{label}: {idx}")

# memastikan seluruh split memiliki label yang dikenal
for split in dataset:
    unknown = set(dataset[split]["class_label"]) - set(label2id)

    if unknown:
        raise ValueError(f"Label tidak dikenal pada {split}: {unknown}")

# MEMUAT TOKENIZER
print("\nMemuat tokenizer BERTweet...")

tokenizer = AutoTokenizer.from_pretrained(
    "vinai/bertweet-base",
    use_fast=False,
    normalization=True
)

# TOKENISASI DAN LABEL ENCODING
def preprocess_function(examples):

    encoded = tokenizer(
        examples["tweet_text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

    encoded["labels"] = [
        label2id[label]
        for label in examples["class_label"]
    ]

    return encoded


print("\nMelakukan tokenisasi...")

tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
    desc="Tokenisasi dataset"
)

# MENYIMPAN HASIL
tokenized_dataset.save_to_disk(
    str(OUTPUT_DIR / "tokenized_humaid")
)

with open(
    OUTPUT_DIR / "label_mapping.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        {
            "label2id": label2id,
            "id2label": id2label
        },
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n=== DATASET BERHASIL DISIAPKAN ===")

for split, data in tokenized_dataset.items():
    print(f"{split}: {len(data)} data")

print("\nJumlah kelas:", len(labels))
print("Max length:", MAX_LENGTH)
print("Hasil disimpan di:", OUTPUT_DIR)