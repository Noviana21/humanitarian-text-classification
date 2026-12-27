from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np

print("Memuat tokenizer BERTweet...")

tokenizer = AutoTokenizer.from_pretrained(
    "vinai/bertweet-base",
    use_fast=False
)

print("Batas maksimum tokenizer:", tokenizer.model_max_length)

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

texts = dataset["train"]["tweet_text"]

print("\nMenghitung panjang token...")

token_lengths = []

for text in texts:
    tokens = tokenizer(
        text,
        truncation=False,
        add_special_tokens=True
    )
    token_lengths.append(len(tokens["input_ids"]))

token_lengths = np.array(token_lengths)

print("\n=== STATISTIK PANJANG TOKEN TRAIN ===")
print("Jumlah tweet:", len(token_lengths))
print("Minimum:", token_lengths.min())
print("Rata-rata:", round(token_lengths.mean(), 2))
print("Median:", np.median(token_lengths))
print("Persentil 90:", np.percentile(token_lengths, 90))
print("Persentil 95:", np.percentile(token_lengths, 95))
print("Persentil 99:", np.percentile(token_lengths, 99))
print("Maksimum:", token_lengths.max())

# persentase tweet yang melebihi batas token
for limit in [64, 128]:
    count = np.sum(token_lengths > limit)
    percentage = count / len(token_lengths) * 100

    print(
        f"\nTweet lebih dari {limit} token: "
        f"{count} ({percentage:.2f}%)"
    )