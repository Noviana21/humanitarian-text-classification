from transformers import AutoTokenizer

models = {
    "BERTweet base": "vinai/bertweet-base",
    "BERTweet checkpoint": "models/bertweet_run_002/best",
    "DAPT checkpoint": "models/dapt_bertweet_run_001/best",
}

texts = [
    "We need urgent medical supplies after the earthquake.",
    "People are trapped under the collapsed building.",
    "Please help us find missing family members.",
]

for name, path in models.items():
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        normalization=True
    )

    print("Tokenizer:", type(tokenizer).__name__)

    for text in texts:
        encoded = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128
        )

        print("\nText:", text)
        print("Token IDs:", encoded["input_ids"][:20])
        print("Tokens:", tokenizer.convert_ids_to_tokens(
            encoded["input_ids"][:20]
        ))