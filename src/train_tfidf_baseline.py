
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib
from pathlib import Path
import json


# DATASET
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/QCRI/HumAID-all/resolve/main/data/test-00000-of-00001.parquet"
    }
)

train_df = dataset["train"].to_pandas()
val_df = dataset["validation"].to_pandas()


# LABEL MAPPING
labels = sorted(train_df["class_label"].unique())

label2id = {
    label: i for i, label in enumerate(labels)
}

y_train = train_df["class_label"].map(label2id)
y_val = val_df["class_label"].map(label2id)


# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=100000,
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train_df["tweet_text"])
X_val = vectorizer.transform(val_df["tweet_text"])


# Penomoran eksperimen otomatis
model_root = Path("models")
report_root = Path("outputs/reports")

model_root.mkdir(parents=True, exist_ok=True)
report_root.mkdir(parents=True, exist_ok=True)

existing_runs = []

for folder in model_root.glob("tfidf_run_*"):
    try:
        number = int(folder.name.split("_")[-1])
        existing_runs.append(number)
    except ValueError:
        continue

run_number = max(existing_runs, default=0) + 1

run_name = f"tfidf_run_{run_number:03d}"

print(f"\nNomor eksperimen: {run_name}")


# MENJALANKAN EKSPERIMEN
experiments = {
    "none": None,
    "balanced": "balanced"
}

for experiment_name, class_weight_value in experiments.items():

    print("\n" + "=" * 50)
    print(f"EKSPERIMEN: {experiment_name.upper()}")
    print("=" * 50)

    # training model
    model = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight_value,
        random_state=42
    )

    print("Training Logistic Regression...")
    model.fit(X_train, y_train)

    # evaluasi validation
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    report = classification_report(
        y_val,
        predictions,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_val, predictions)

    print("\nAccuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        predictions,
        target_names=labels,
        digits=4,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(matrix)


    # SAVE HASIL EKSPERIMEN
    model_dir = model_root / run_name / experiment_name

    model_dir.mkdir(parents=True, exist_ok=True)

    # save model
    joblib.dump(
        model,
        model_dir / "model.joblib"
    )

    # save vectorizer
    joblib.dump(
        vectorizer,
        model_dir / "vectorizer.joblib"
    )

    # save label mapping
    with open(
        model_dir / "label_mapping.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(label2id, f, indent=4)

    # save classification report dan accuracy
    report_data = {
        "experiment": experiment_name,
        "run": run_name,
        "accuracy": accuracy,
        "class_weight": class_weight_value,
        "classification_report": report
    }

    with open(
        report_root / f"{run_name}_{experiment_name}_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report_data, f, indent=4)

    # save confusion matrix
    with open(
        report_root / f"{run_name}_{experiment_name}_confusion_matrix.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(matrix.tolist(), f, indent=4)

    print(f"\nArtefak {experiment_name} berhasil disimpan.")
    print(f"Lokasi model: {model_dir}")


print("\n" + "=" * 50)
print("SEMUA EKSPERIMEN SELESAI.")
print(f"Nomor eksperimen: {run_name}")
print("=" * 50)
