
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)


# KONFIGURASI
MODEL_CONFIGS = {
    "BERTweet": {
        "path": "models/bertweet_run_002/best",
        "tokenizer_path": "vinai/bertweet-base"
    },
    "DAPT-BERTweet": {
        "path": "models/dapt_bertweet_run_001/best",
        "tokenizer_path": r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best"
    }
}

TEST_DATA_URL = (
    "https://huggingface.co/datasets/QCRI/HumAID-all/"
    "resolve/main/data/test-00000-of-00001.parquet"
)

TRAIN_DATA_URL = (
    "https://huggingface.co/datasets/QCRI/HumAID-all/"
    "resolve/main/data/train-00000-of-00001.parquet"
)

MAX_LENGTH = 128
BATCH_SIZE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_FP16 = DEVICE.type == "cuda"

OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("FP16:", USE_FP16)
print("Batch size:", BATCH_SIZE)


# LABEL DAN TEST DATASET
print("\nMemuat dataset...")

VALIDATION_DATA_URL = (
    "https://huggingface.co/datasets/QCRI/HumAID-all/"
    "resolve/main/data/validation-00000-of-00001.parquet"
)

dataset = load_dataset(
    "parquet",
    data_files={
        "train": TRAIN_DATA_URL,
        "validation": VALIDATION_DATA_URL,
        "test": TEST_DATA_URL
    }
)

train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

labels = sorted(train_df["class_label"].unique())

label2id = {
    label: idx
    for idx, label in enumerate(labels)
}

test_df["label"] = (
    test_df["class_label"].map(label2id)
)

if test_df["label"].isna().any():
    raise ValueError("Ada label test yang tidak ditemukan di train.")

test_df["label"] = test_df["label"].astype(int)

print("Jumlah test:", len(test_df))
print("Jumlah kelas:", len(labels))


# DATASET CLASS
class TweetDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.texts = (
            dataframe["tweet_text"]
            .astype(str)
            .tolist()
        )

        self.labels = dataframe["label"].tolist()

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        item = {
            key: torch.tensor(
                value[idx],
                dtype=torch.long
            )
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return item


# FUNGSI EVALUASI
def evaluate_model(model_name, model_path, tokenizer_path):

    print("\n" + "=" * 55)
    print("EVALUASI:", model_name)
    print("=" * 55)

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {model_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        normalization=True
    )
    print("Tokenizer:", type(tokenizer).__name__)

    # model hasil fine-tuning
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(DEVICE)
    model.eval()

    # DataLoader
    test_dataset = TweetDataset(
        test_df,
        tokenizer
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=USE_FP16
    )

    all_predictions = []
    all_labels = []

    total_loss = 0.0
    total_samples = 0

    # inference
    with torch.inference_mode():

        progress_bar = tqdm(
            test_loader,
            desc=f"Evaluating {model_name}",
            leave=True,
            dynamic_ncols=True
        )

        for batch in progress_bar:

            batch = {
                key: value.to(
                    DEVICE,
                    non_blocking=True
                )
                for key, value in batch.items()
            }

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_FP16
            ):

                outputs = model(**batch)

            batch_size = batch["labels"].size(0)

            total_loss += (
                outputs.loss.item() * batch_size
            )

            total_samples += batch_size

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                batch["labels"].cpu().numpy()
            )

            progress_bar.set_postfix(
                loss=f"{outputs.loss.item():.4f}"
            )

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)

    # menghitung metrik
    test_loss = total_loss / total_samples

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(labels)))
    )

    # menampilkan hasil
    print("\n===== HASIL TEST:", model_name, "=====")

    print("Test Loss:", test_loss)
    print("Accuracy:", accuracy)
    print("Macro Precision:", precision)
    print("Macro Recall:", recall)
    print("Macro-F1:", macro_f1)

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            digits=4,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    # save laporan
    safe_name = model_name.lower().replace("-", "_")

    report_data = {
        "model": model_name,
        "checkpoint": str(model_path),
        "dataset": "QCRI/HumAID-all",
        "split": "test",
        "test_samples": len(test_df),
        "num_classes": len(labels),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "precision": "FP16" if USE_FP16 else "FP32",
        "test_loss": test_loss,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }

    report_path = (
        OUTPUT_DIR /
        f"{safe_name}_test_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report_data,
            f,
            indent=4
        )

    # save confusion matrix CSV
    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_path = (
        OUTPUT_DIR /
        f"{safe_name}_test_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_path)

    print("\nLaporan disimpan:", report_path)
    print("Confusion matrix disimpan:", matrix_path)

    # clean model dari GPU
    del model
    del tokenizer
    del test_dataset
    del test_loader

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "test_loss": test_loss,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "macro_f1": macro_f1
    }


# EVALUASI KEDUA MODEL
all_results = []

for model_name, config in MODEL_CONFIGS.items():

    result = evaluate_model(
        model_name,
        config["path"],
        config["tokenizer_path"]
    )

    all_results.append(result)


# RINGKASAN PERBANDINGAN
comparison_df = pd.DataFrame(all_results)

print("\n" + "=" * 55)
print("PERBANDINGAN HASIL TEST")
print("=" * 55)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

comparison_path = (
    OUTPUT_DIR /
    "transformer_test_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

comparison_json = (
    OUTPUT_DIR /
    "transformer_test_comparison.json"
)

with open(
    comparison_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_results,
        f,
        indent=4
    )

print("\nEvaluasi seluruh model selesai.")
print("Comparison CSV:", comparison_path)
print("Comparison JSON:", comparison_json)
