
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


# PATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEST_DIR = (
    PROJECT_ROOT
    / "models"
    / "tokenizers"
    / "bertweet"
)

SOURCE_NAME = "vinai/bertweet-base"


# DOWNLOAD FILE TOKENIZER (REAL)
def download_tokenizer():

    print("Mengambil file tokenizer asli dari Hugging Face...")

    # Bersihkan hasil penyimpanan sebelumnya
    if DEST_DIR.exists():
        shutil.rmtree(DEST_DIR)

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=SOURCE_NAME,
        local_dir=str(DEST_DIR),
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.codes",
            "*.model",
            "*.vocab",
            "*.merges",
        ],
    )

    print("File tokenizer berhasil diunduh.")
    print("Lokasi:", DEST_DIR)


# VERIFIKASI TOKENIZER
def verify_tokenizer():

    print("\nMemuat tokenizer asli...")

    original = AutoTokenizer.from_pretrained(
        SOURCE_NAME,
        normalization=True
    )

    print("Memuat tokenizer lokal...")

    local = AutoTokenizer.from_pretrained(
        DEST_DIR,
        normalization=True
    )

    test_texts = [
        "We need urgent medical supplies and rescue assistance.",
        "People are trapped after the earthquake.",
        "Please help families affected by the disaster.",
        "Emergency shelters are needed immediately.",
    ]

    print("\nMembandingkan token ID...")

    for i, text in enumerate(test_texts, start=1):

        original_ids = original(
            text,
            truncation=True,
            max_length=128
        )["input_ids"]

        local_ids = local(
            text,
            truncation=True,
            max_length=128
        )["input_ids"]

        if original_ids != local_ids:

            print(f"\nTokenisasi berbeda pada teks ke-{i}")
            print("Original:", original_ids)
            print("Local:", local_ids)

            raise AssertionError(
                "Tokenisasi lokal tidak identik dengan sumber asli."
            )

        print(f"Teks {i}: cocok")

    print("\nContoh token:")
    print(local.tokenize(test_texts[0]))

    print("\nVERIFIKASI TOKENIZER BERHASIL!")


# MAIN
if __name__ == "__main__":

    download_tokenizer()
    verify_tokenizer()
