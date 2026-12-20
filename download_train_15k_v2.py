
import json
import hashlib
import os
import shutil
from pathlib import Path

from datasets import load_dataset
from PIL import Image

DATASET_NAME = "pixparse/docvqa-single-page-questions"
BASE_DIR = Path.home() / "Multimodal_Document_VQA"
OUTPUT_DIR = BASE_DIR / "datasets/docvqa/full"
IMAGE_DIR = OUTPUT_DIR / "images"
OUTPUT_FILE = OUTPUT_DIR / "train.jsonl"

TARGET = 15000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def repair_and_load_existing():

    backup = OUTPUT_DIR / "train_before_v2_backup.jsonl"

    if OUTPUT_FILE.exists() and not backup.exists():
        shutil.copy2(OUTPUT_FILE, backup)

    existing_ids = set()
    valid_records = []

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:

            for line_number, line in enumerate(f, 1):
                try:
                    record = json.loads(line)
                    qid = str(record["question_id"])

                    if qid not in existing_ids:
                        existing_ids.add(qid)
                        valid_records.append(record)

                except (json.JSONDecodeError, KeyError, TypeError):
                    print(f"Skipping damaged line: {line_number}")

        temp = OUTPUT_DIR / "train_repaired.tmp"

        with open(temp, "w", encoding="utf-8") as f:
            for record in valid_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        os.replace(temp, OUTPUT_FILE)

    print("Existing valid records:", len(existing_ids))
    return existing_ids


def main():

    existing_ids = repair_and_load_existing()

    if len(existing_ids) >= TARGET:
        print("15,000 target already reached.")
        return

    print("Remaining records:", TARGET - len(existing_ids))
    print("Loading Hugging Face training split...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    added = 0
    scanned = 0

    with open(OUTPUT_FILE, "a", encoding="utf-8") as output:

        for item in dataset:

            scanned += 1
            qid = str(item["question_id"])

            if qid in existing_ids:
                continue

            metadata = item.get("other_metadata") or {}
            original_name = metadata.get("image", f"train_{qid}")

            image_hash = hashlib.sha1(
                str(original_name).encode("utf-8")
            ).hexdigest()

            image_path = IMAGE_DIR / f"{image_hash}.png"

            image = item["image"]

            if not isinstance(image, Image.Image):
                raise TypeError(f"Unexpected image type: {type(image)}")

            if not image_path.exists():
                image.convert("RGB").save(image_path, format="PNG")

            record = {
                "question_id": qid,
                "question": item["question"],
                "answers": item["answers"],
                "data_split": item["data_split"],
                "image": str(image_path.relative_to(BASE_DIR)),
                "ocr_results": item["ocr_results"],
                "other_metadata": item["other_metadata"]
            }

            output.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )
            output.flush()

            existing_ids.add(qid)
            added += 1

            if added % 100 == 0:
                print(
                    f"Scanned: {scanned} | "
                    f"Added: {added} | "
                    f"Total: {len(existing_ids)}/{TARGET}",
                    flush=True
                )

            if len(existing_ids) >= TARGET:
                break

    print("\nDOWNLOAD FINISHED")
    print("New records:", added)
    print("Total training records:", len(existing_ids))


if __name__ == "__main__":
    main()
