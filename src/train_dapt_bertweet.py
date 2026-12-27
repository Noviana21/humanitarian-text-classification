
import json
import random
import math
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)


# KONFIGURASI EKSPERIMEN
MODEL_NAME = r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best"

MAX_LENGTH = 128
EPOCHS = 3
LEARNING_RATE = 2e-5

BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8

WEIGHT_DECAY = 0.01
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_FP16 = DEVICE.type == "cuda"

print("Device:", DEVICE)
print("FP16:", USE_FP16)
print("Batch size:", BATCH_SIZE)
print("Effective batch size:",
      BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)


# REPRODUCIBILITY
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# MEMUAT DATASET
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

labels = sorted(train_df["class_label"].unique())

label2id = {
    label: i for i, label in enumerate(labels)
}

id2label = {
    i: label for label, i in label2id.items()
}

train_df["label"] = train_df["class_label"].map(label2id)
val_df["label"] = val_df["class_label"].map(label2id)

print("Jumlah train:", len(train_df))
print("Jumlah validation:", len(val_df))
print("Jumlah kelas:", len(labels))


# TOKENIZER
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    normalization=True
)

print("Tokenizer:", type(tokenizer).__name__)


# TOKENISASI DATASET
class TweetDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.labels = dataframe["label"].tolist()

        self.encodings = tokenizer(
            dataframe["tweet_text"].astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        item = {
            key: torch.tensor(value[idx], dtype=torch.long)
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return item


train_dataset = TweetDataset(
    train_df, tokenizer, MAX_LENGTH
)

val_dataset = TweetDataset(
    val_df, tokenizer, MAX_LENGTH
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=USE_FP16
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=USE_FP16
)


# MEMUAT MODEL BERTWEET
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    label2id=label2id,
    id2label=id2label
)

# mengaktifkan gradient checkpointing
model.gradient_checkpointing_enable()

model.to(DEVICE)

print("Model berhasil dimuat.")


# OPTIMIZER DAN SCHEDULER
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

steps_per_epoch = math.ceil(
    len(train_loader) / GRADIENT_ACCUMULATION_STEPS
)

total_steps = steps_per_epoch * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_FP16
)


# PENOMORAN EKSPERIMEN OTOMATIS
model_root = Path("models")
report_root = Path("outputs/reports")

model_root.mkdir(parents=True, exist_ok=True)
report_root.mkdir(parents=True, exist_ok=True)

existing_runs = []

for folder in model_root.glob("dapt_bertweet_run_*"):
    try:
        existing_runs.append(
            int(folder.name.split("_")[-1])
        )
    except ValueError:
        pass

run_number = max(existing_runs, default=0) + 1

run_name = f"dapt_bertweet_run_{run_number:03d}"

model_dir = model_root / run_name

model_dir.mkdir(parents=True, exist_ok=False)

print("Nomor eksperimen:", run_name)


# FUNGSI EVALUASI
def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Validation",
            leave=False,
            dynamic_ncols=True
        ):

            batch = {
                key: value.to(DEVICE, non_blocking=True)
                for key, value in batch.items()
            }

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_FP16
            ):

                outputs = model(**batch)

            total_loss += outputs.loss.item()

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

    return (
        total_loss / len(loader),
        np.array(all_labels),
        np.array(all_predictions)
    )


# TRAINING
best_macro_f1 = -1
history = []

for epoch in range(EPOCHS):

    print(f"\n===== EPOCH {epoch + 1}/{EPOCHS} =====")

    model.train()

    total_train_loss = 0

    optimizer.zero_grad()

    progress_bar = tqdm(
        train_loader,
        desc=f"Training Epoch {epoch + 1}/{EPOCHS}",
        leave=True,
        dynamic_ncols=True
    )

    for step, batch in enumerate(progress_bar):

        batch = {
            key: value.to(DEVICE, non_blocking=True)
            for key, value in batch.items()
        }

        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_FP16
        ):

            outputs = model(**batch)

            loss = outputs.loss

        total_train_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

        scaler.scale(
            loss / GRADIENT_ACCUMULATION_STEPS
        ).backward()

        if (
            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            or (step + 1) == len(train_loader)
        ):

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()
            optimizer.zero_grad()

    train_loss = total_train_loss / len(train_loader)

    # evaluasi validation
    val_loss, y_true, y_pred = evaluate(
        model, val_loader
    )

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("Train Loss:", train_loss)
    print("Validation Loss:", val_loss)
    print("Accuracy:", accuracy)
    print("Macro-F1:", macro_f1)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    # save checkpoint terbaik
    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        best_dir = model_dir / "best"

        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

        print("Best checkpoint berhasil disimpan.")

    # save riwayat setiap epoch
    with open(
        model_dir / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(history, f, indent=4)


# EVALUASI CHECKPOINT TERBAIK
model = AutoModelForSequenceClassification.from_pretrained(
    model_dir / "best"
).to(DEVICE)

val_loss, y_true, y_pred = evaluate(
    model, val_loader
)

report = classification_report(
    y_true,
    y_pred,
    target_names=labels,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(y_true, y_pred)

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

print("\n===== HASIL VALIDATION TERBAIK =====")

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=labels,
    digits=4,
    zero_division=0
))

print("\nConfusion Matrix:")
print(matrix)


# SAVE HASIL EKSPERIMEN

with open(
    model_dir / "label_mapping.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(label2id, f, indent=4)

report_data = {
    "run": run_name,
    "model": MODEL_NAME,
    "dataset": "QCRI/HumAID-all",
    "train_samples": len(train_df),
    "validation_samples": len(val_df),
    "num_classes": len(labels),
    "max_length": MAX_LENGTH,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "effective_batch_size": (
        BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    ),
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "precision": "FP16" if USE_FP16 else "FP32",
    "gradient_checkpointing": True,
    "class_weight": None,
    "validation_loss": val_loss,
    "accuracy": accuracy,
    "precision_macro": precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    ),
    "recall_macro": recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    ),
    "macro_f1": macro_f1,
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

with open(
    report_root / f"{run_name}_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report_data, f, indent=4)

print("\nTraining selesai.")
print("Model:", model_dir)
print("Report:", report_root / f"{run_name}_report.json")
