from transformers import AutoTokenizer

models = {
    "BERTweet base": "vinai/bertweet-base",
    "BERTweet checkpoint tokenizer": "models/bertweet_run_002/best",
    "DAPT original tokenizer": r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best",
    "DAPT fine-tuned tokenizer": "models/dapt_bertweet_run_001/best",
}

text = "We need urgent medical supplies after the earthquake."

for name, path in models.items():
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        normalization=True
    )

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128
    )

    print("Tokenizer:", type(tokenizer).__name__)
    print("Vocab size:", tokenizer.vocab_size)
    print("Token IDs:", encoded["input_ids"][:20])
    print("Tokens:", tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][:20]
    ))