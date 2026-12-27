from transformers import AutoTokenizer
import json

base_path = "vinai/bertweet-base"

dapt_path = r"D:\SKRIPSI\opendisasterner\models\bertweet_dapt_v3\best"

base_tokenizer = AutoTokenizer.from_pretrained(
    base_path,
    use_fast=False
)

dapt_tokenizer = AutoTokenizer.from_pretrained(
    dapt_path,
    local_files_only=True,
    use_fast=False
)

print("=== BASE TOKENIZER ===")
print("Class:", type(base_tokenizer))
print("Special tokens:", base_tokenizer.special_tokens_map)
print("Tokenizer config:")
print(json.dumps(base_tokenizer.init_kwargs, indent=2, default=str))

print("\n=== DAPT TOKENIZER ===")
print("Class:", type(dapt_tokenizer))
print("Special tokens:", dapt_tokenizer.special_tokens_map)
print("Tokenizer config:")
print(json.dumps(dapt_tokenizer.init_kwargs, indent=2, default=str))