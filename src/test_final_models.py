
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "BERTweet": {
        "model_path": PROJECT_ROOT / "models/final/bertweet",
        "tokenizer_path": (
            PROJECT_ROOT / "models/tokenizers/bertweet"
        ),
    },
    "DAPT-BERTweet": {
        "model_path": PROJECT_ROOT / "models/final/dapt_bertweet",
        "tokenizer_path": (
            PROJECT_ROOT / "models/tokenizers/dapt_bertweet"
        ),
    },
}

MAX_LENGTH = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# hanya contoh teks untuk pengujian
sample_text = (
    "We need urgent medical supplies and rescue assistance."
)


def test_model(model_name, config):

    print("\n" + "=" * 50)
    print("MENGUJI:", model_name)
    print("=" * 50)

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_path"]
    ).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer_path"],
        normalization=True
    )

    model.eval()

    inputs = tokenizer(
        sample_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    predicted_id = probabilities.argmax(dim=1).item()
    confidence = probabilities[0, predicted_id].item()

    predicted_label = model.config.id2label.get(
        predicted_id,
        model.config.id2label.get(str(predicted_id))
    )

    print("Device:", DEVICE)
    print("Jumlah kelas:", model.config.num_labels)
    print("Predicted ID:", predicted_id)
    print("Predicted label:", predicted_label)
    print("Confidence:", round(confidence, 4))

    assert model.config.num_labels == 10
    assert probabilities.shape == (1, 10)
    assert torch.isfinite(probabilities).all()

    print("Status: BERHASIL")

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():

    for model_name, config in MODELS.items():
        test_model(model_name, config)

    print("\nSEMUA MODEL BERHASIL DIUJI.")


if __name__ == "__main__":
    main()
