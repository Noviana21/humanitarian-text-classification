
import shutil
from pathlib import Path

from transformers import AutoTokenizer


# SOURCE DAN TUJUAN
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = Path(
    r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best"
)

DEST_DIR = (
    PROJECT_ROOT
    / "models"
    / "tokenizers"
    / "dapt_bertweet"
)

# file yang dibutuhkan tokenizer
TOKENIZER_EXTENSIONS = [
    "*.json",
    "*.txt",
    "*.codes",
    "*.model",
    "*.vocab",
    "*.merges",
]


# SALIN FILE TOKENIZER
def copy_tokenizer():

    print("Sumber:", SOURCE_DIR)
    print("Tujuan:", DEST_DIR)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Folder sumber tidak ditemukan: {SOURCE_DIR}"
        )

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    files_to_copy = {}

    for pattern in TOKENIZER_EXTENSIONS:
        for file_path in SOURCE_DIR.glob(pattern):
            if file_path.is_file():
                files_to_copy[file_path.name] = file_path

    if not files_to_copy:
        raise RuntimeError(
            "Tidak ditemukan file tokenizer di folder sumber."
        )

    for filename, source_file in files_to_copy.items():

        destination_file = DEST_DIR / filename

        shutil.copy2(
            source_file,
            destination_file
        )

        print("Disalin:", filename)

    print("\nJumlah file disalin:", len(files_to_copy))


# VERIFIKASI TOKENIZER
def verify_tokenizer():

    print("\nMemuat tokenizer asli...")
    original_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_DIR,
        normalization=True
    )

    print("Memuat tokenizer hasil salinan...")
    copied_tokenizer = AutoTokenizer.from_pretrained(
        DEST_DIR,
        normalization=True
    )

    test_texts = [
        "We need urgent medical supplies and rescue assistance.",
        "People are trapped after the earthquake.",
        "Please help families affected by the disaster.",
        "Emergency shelters are needed immediately.",
    ]

    print("\nMembandingkan tokenisasi...")

    for text in test_texts:

        original_ids = original_tokenizer(
            text,
            truncation=True,
            max_length=128
        )["input_ids"]

        copied_ids = copied_tokenizer(
            text,
            truncation=True,
            max_length=128
        )["input_ids"]

        if original_ids != copied_ids:
            raise AssertionError(
                f"Tokenisasi berbeda untuk teks:\n{text}"
            )

    print("Semua token ID sama dengan tokenizer asli.")

    print("\nContoh tokens:")
    print(
        copied_tokenizer.tokenize(test_texts[0])
    )

    print("\nVERIFIKASI TOKENIZER BERHASIL!")


# MAIN
if __name__ == "__main__":

    copy_tokenizer()
    verify_tokenizer()
    
