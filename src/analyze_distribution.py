from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ataset
print("Memuat HumAID-all...")

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

# menggabungkan distribusi label dari setiap split
distribution = []

for split_name, split_data in dataset.items():
    label_counts = pd.Series(split_data["class_label"]).value_counts()

    for label, count in label_counts.items():
        distribution.append({
            "split": split_name,
            "class_label": label,
            "count": count
        })

df = pd.DataFrame(distribution)

# menampilkan distribusi kelas
print("\n=== DISTRIBUSI KELAS ===")
print(
    df.pivot(
        index="class_label",
        columns="split",
        values="count"
    ).fillna(0).astype(int).to_string()
)

# menampilkan distribusi khusus data train
train_distribution = (
    df[df["split"] == "train"]
    .sort_values("count", ascending=False)
)

print("\n=== DISTRIBUSI KELAS TRAIN ===")
print(train_distribution.to_string(index=False))

# persentase kelas train
total_train = train_distribution["count"].sum()

print("\n=== PERSENTASE KELAS TRAIN ===")

for _, row in train_distribution.iterrows():
    percentage = (row["count"] / total_train) * 100
    print(f"{row['class_label']}: {percentage:.2f}%")

# hasil distribusi
output_dir = Path("outputs/reports")
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_dir / "class_distribution.csv",
    index=False
)

# grafik distribusi kelas train
plt.figure(figsize=(12, 6))

plt.bar(
    train_distribution["class_label"],
    train_distribution["count"]
)

plt.title("HumAID-all: Class Distribution (Training Set)")
plt.xlabel("Class Label")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    output_dir / "class_distribution_train.png",
    dpi=300
)

plt.show()

print("\nHasil berhasil disimpan di outputs/reports/")