
import json
from pathlib import Path
from transformers import AutoConfig

checkpoints = {
    "BERTweet": Path("models/bertweet_run_002/best"),
    "DAPT-BERTweet": Path("models/dapt_bertweet_run_001/best")
}

for name, path in checkpoints.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Checkpoint exists:", path.exists())

    config = AutoConfig.from_pretrained(path)

    print("\nJumlah label:", config.num_labels)
    print("\nLabel2id dari config:")
    print(config.label2id)

    print("\nId2label dari config:")
    print(config.id2label)

    mapping_path = path.parent / "label_mapping.json"

    if mapping_path.exists():
        with open(mapping_path, encoding="utf-8") as f:
            mapping = json.load(f)

        print("\nLabel mapping dari training:")
        print(mapping)
    else:
        print("\nlabel_mapping.json tidak ditemukan")
