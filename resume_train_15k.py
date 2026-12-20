
import json
import hashlib
from pathlib import Path

from datasets import load_dataset
from PIL import Image
DATASET_NAME = "pixparse/docvqa-single-page-questions"

BASE_DIR = Path.home() / "Multimodal_Document_VQA"
OUTPUT_DIR = BASE_DIR / "datasets" / "docvqa" / "full"
IMAGE_DIR = OUTPUT_DIR / "images"
OUTPUT_FILE = OUTPUT_DIR / "train.jsonl"

TARGET = 15000

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# Read existing records so we never append duplicates.
existing_ids = set()

if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                existing_ids.add(str(record["question_id"]))

print("Existing training records:", len(existing_ids))
print("Target training records:", TARGET)

if len(existing_ids) >= TARGET:
    print("Target already reached. Nothing to download.")
    raise SystemExit

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

added = 0

with open(OUTPUT_FILE, "a", encoding="utf-8") as file:

    for item in dataset:

        question_id = str(item["question_id"])

        if question_id in existing_ids:
            continue

        metadata = item.get("other_metadata") or {}
        original_name = metadata.get("image")

        if not original_name:
            original_name = f"train_{question_id}"

        image_hash = hashlib.sha1(
            str(original_name).encode("utf-8")
        ).hexdigest()

        image_filename = f"{image_hash}.png"
        image_path = IMAGE_DIR / image_filename

        image = item["image"]

        if not isinstance(image, Image.Image):
            raise TypeError(f"Unexpected image: {type(image)}")

        if not image_path.exists():
            image.convert("RGB").save(image_path, format="PNG")

        record = {
            "question_id": question_id,
            "question": item["question"],
            "answers": item["answers"],
            "data_split": item["data_split"],
            "image": str(image_path.relative_to(BASE_DIR)),
            "ocr_results": item["ocr_results"],
            "other_metadata": item["other_metadata"]
        }

        file.write(
            json.dumps(record, ensure_ascii=False, default=str) + "\n"
        )
        file.flush()

        existing_ids.add(question_id)
        added += 1

        if added % 500 == 0:
            print(
                f"Added {added} | "
                f"Total training records: {len(existing_ids)}"
            )

        if len(existing_ids) >= TARGET:
            break

print("\nTraining dataset preparation finished.")
print("New records added:", added)
print("Final unique training records:", len(existing_ids))
