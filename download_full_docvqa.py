
import json
import hashlib
from pathlib import Path
from itertools import islice

from datasets import load_dataset
from PIL import Image

DATASET_NAME = "pixparse/docvqa-single-page-questions"

BASE_DIR = Path.home() / "Multimodal_Document_VQA"
OUTPUT_DIR = BASE_DIR / "datasets" / "docvqa" / "full"
IMAGE_DIR = OUTPUT_DIR / "images"

LIMITS = {
    "train": 39463,
    "validation": 5349
}

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_image_filename(item, split_name):
    metadata = item.get("other_metadata") or {}
    original_name = metadata.get("image")

    if not original_name:
        original_name = f"{split_name}_{item['question_id']}"

    image_hash = hashlib.sha1(
        str(original_name).encode("utf-8")
    ).hexdigest()

    return f"{image_hash}.png"


def download_split(split_name, limit):
    print(f"\nStarting {split_name}: {limit} examples")

    dataset = load_dataset(
        DATASET_NAME,
        split=split_name,
        streaming=True
    )

    output_file = OUTPUT_DIR / f"{split_name}.jsonl"
    count = 0

    with open(output_file, "w", encoding="utf-8") as file:
        for item in islice(dataset, limit):

            question_id = str(item["question_id"])
            image_filename = get_image_filename(item, split_name)
            image_path = IMAGE_DIR / image_filename

            image = item["image"]

            if not isinstance(image, Image.Image):
                raise TypeError(
                    f"Unexpected image type: {type(image)}"
                )

            if not image_path.exists():
                image.convert("RGB").save(
                    image_path,
                    format="PNG"
                )

            record = {
                "question_id": question_id,
                "question": item["question"],
                "answers": item["answers"],
                "data_split": item["data_split"],
                "image": str(
                    image_path.relative_to(BASE_DIR)
                ),
                "ocr_results": item["ocr_results"],
                "other_metadata": item["other_metadata"]
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

            count += 1

            if count % 500 == 0:
                print(f"{split_name}: {count}/{limit} completed")

    print(f"Completed {split_name}: {count} records")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, limit in LIMITS.items():
        download_split(split_name, limit)

    print("\nFULL DOCVQA DOWNLOAD COMPLETED!")


if __name__ == "__main__":
    main()
