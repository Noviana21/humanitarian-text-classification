
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 128

MODEL_CONFIGS = {
    "BERTweet": {
        "model_path": PROJECT_ROOT / "models/final/bertweet",
        "tokenizer_path": PROJECT_ROOT / "models/tokenizers/bertweet",
    },
    "DAPT-BERTweet": {
        "model_path": PROJECT_ROOT / "models/final/dapt_bertweet",
        "tokenizer_path": PROJECT_ROOT / "models/tokenizers/dapt_bertweet",
    },
}


def load_model(model_name):

    config = MODEL_CONFIGS[model_name]

    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer_path"],
        normalization=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_path"]
    )

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


def predict(text, model, tokenizer):

    inputs = tokenizer(
        text,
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
        )[0]

    predicted_id = int(probabilities.argmax().item())

    id2label = model.config.id2label

    predicted_label = id2label.get(
        predicted_id,
        id2label.get(str(predicted_id))
    )

    confidence = float(probabilities[predicted_id].item())

    return {
        "label": predicted_label,
        "confidence": confidence,
        "probabilities": {
            id2label.get(i, id2label.get(str(i))): float(probabilities[i].item())
            for i in range(len(probabilities))
        }
    }
