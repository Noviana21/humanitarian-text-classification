
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# KONFIGURASI PATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_CONFIGS = {
    "bertweet": {
        "checkpoint": PROJECT_ROOT / "models/bertweet_run_002/best",
        "tokenizer_source": "vinai/bertweet-base",
    },
    "dapt_bertweet": {
        "checkpoint": PROJECT_ROOT / "models/dapt_bertweet_run_001/best",
        "tokenizer_source": (
            r"D:\SKRIPSI\opendisasterner"
            r"\models\bertweet_dapt_v3\best"
        ),
    },
}

FINAL_ROOT = PROJECT_ROOT / "models" / "final"

LABELS = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]


# VALIDASI TOKENIZER
def verify_tokenizer(tokenizer, model_name):

    sample_text = (
        "We need urgent medical supplies and rescue assistance."
    )

    encoded = tokenizer(
        sample_text,
        truncation=True,
        max_length=128
    )

    token_ids = encoded["input_ids"]

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    print(f"\nTokenizer {model_name}:")
    print("Tokenizer type:", type(tokenizer).__name__)
    print("Sample tokens:", tokens)

    if len(token_ids) == 0:
        raise ValueError(
            f"Tokenizer {model_name} menghasilkan token kosong."
        )


# FINALISASI MODEL
def finalize_model(model_name, config):

    checkpoint_path = config["checkpoint"]
    tokenizer_source = config["tokenizer_source"]

    final_dir = FINAL_ROOT / model_name
    final_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("FINALISASI:", model_name)
    print("=" * 55)

    # Pastikan checkpoint tersedia
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {checkpoint_path}"
        )

    # memuat model dari checkpoint terbaik
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path
    )

    # memeriksa jumlah kelas
    if model.config.num_labels != len(LABELS):
        raise ValueError(
            f"Jumlah kelas tidak sesuai pada {model_name}. "
            f"Ditemukan {model.config.num_labels}, "
            f"seharusnya {len(LABELS)}."
        )

    # memuat tokenizer dari sumber aslinya, tidak dari folder checkpoint fine-tuning.
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        normalization=True
    )

    verify_tokenizer(tokenizer, model_name)

    # save model final tanpa menyalin tokenizer checkpoint
    model.save_pretrained(final_dir)

    # save metadata model dan referensi tokenizer
    metadata = {
        "model_name": model_name,
        "checkpoint_source": str(checkpoint_path),
        "tokenizer_source": str(tokenizer_source),
        "num_labels": len(LABELS),
        "labels": LABELS,
        "max_length": 128,
        "tokenizer_note": (
            "Load tokenizer from tokenizer_source. "
            "Do not load tokenizer from the model checkpoint."
        ),
    }

    with open(
        final_dir / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("Model final tersimpan:", final_dir)
    print("Jumlah kelas:", model.config.num_labels)
    print("Tokenizer source:", tokenizer_source)

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# FINALISASI
def main():

    FINAL_ROOT.mkdir(parents=True, exist_ok=True)

    for model_name, config in MODEL_CONFIGS.items():
        finalize_model(model_name, config)

    print("\n" + "=" * 55)
    print("SEMUA MODEL BERHASIL DIFINALISASI")
    print("=" * 55)


if __name__ == "__main__":
    main()
