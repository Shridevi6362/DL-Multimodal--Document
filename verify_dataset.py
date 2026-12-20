import json
from pathlib import Path

BASE = Path.home() / "Multimodal_Document_VQA"
DATA = BASE / "datasets/docvqa/full"

for split in ["train", "validation", "test"]:
    file = DATA / f"{split}.jsonl"

    ids = set()
    missing = 0
    invalid = 0

    with open(file, encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                ids.add(str(record["question_id"]))

                image_path = BASE / record["image"]

                if not image_path.exists():
                    missing += 1

            except Exception:
                invalid += 1

    print(f"\n{split.upper()}")
    print("Unique questions:", len(ids))
    print("Missing images:", missing)
    print("Invalid records:", invalid)
