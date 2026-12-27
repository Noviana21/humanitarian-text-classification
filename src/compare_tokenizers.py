from transformers import AutoTokenizer

# Vanilla BERTweet dengan normalisasi yang disamakan
base_tokenizer = AutoTokenizer.from_pretrained(
    "vinai/bertweet-base",
    use_fast=False,
    normalization=True
)

# DAPT-BERTweet
dapt_tokenizer = AutoTokenizer.from_pretrained(
    r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best",
    local_files_only=True,
    use_fast=False
)

print("=== PERBANDINGAN TOKENIZER ===")

print("Base normalization:", base_tokenizer.init_kwargs.get("normalization"))
print("DAPT normalization:", dapt_tokenizer.init_kwargs.get("normalization"))

print(
    "Vocabulary identik:",
    base_tokenizer.get_vocab() == dapt_tokenizer.get_vocab()
)

samples = [
    "Earthquake victims need urgent rescue and medical assistance",
    "RT @user: Flooding in the city! #disaster",
    "People need food, water, and shelter immediately."
]

for text in samples:
    base_tokens = base_tokenizer.tokenize(text)
    dapt_tokens = dapt_tokenizer.tokenize(text)

    print("\nText:", text)
    print("Base:", base_tokens)
    print("DAPT:", dapt_tokens)
    print("Identik:", base_tokens == dapt_tokens)