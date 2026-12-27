from datasets import load_dataset

print("Memuat HumAID-all...")

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

for split, data in dataset.items():
    print(f"\n{split}: {len(data)} data")
    print("Kolom:", data.column_names)
    print("Contoh:", data[0])