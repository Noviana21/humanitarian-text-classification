from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

# panjang karakter tweet pada train
df = dataset["train"].to_pandas()

df["text_length"] = df["tweet_text"].str.len()

print("=== STATISTIK PANJANG TWEET (TRAIN) ===")
print(df["text_length"].describe())

# panjang tweet
print("\n=== PERSENTIL ===")
print(df["text_length"].quantile(
    [0.50, 0.75, 0.90, 0.95, 0.99]
))

# visual distribusi panjang tweet
plt.figure(figsize=(10, 5))

plt.hist(df["text_length"], bins=50)

plt.title("Distribution of Tweet Length")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")

plt.tight_layout()

output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "tweet_length_distribution.png",
    dpi=300
)

plt.show()