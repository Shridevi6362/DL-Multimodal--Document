
import json
from pathlib import Path
from itertools import islice

from datasets import load_dataset
from PIL import Image

DATASET_NAME = "pixparse/docvqa-single-page-questions"

BASE_DIR = Path.home() / "Multimodal_Document_VQA"
IMAGE_DIR = BASE_DIR / "datasets" / "docvqa" / "images"

LIMITS = {
    "train": 1000,
    "validation": 200
}

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def download_split(split_name, limit):
    print(f"\nDownloading {split_name}: {limit} examples")

    dataset = load_dataset(
        DATASET_NAME,
        split=split_name,
        streaming=True
    )

    output_file = (
        BASE_DIR / "datasets" / "docvqa" / f"{split_name}.jsonl"
    )

    count = 0

    with open(output_file, "w", encoding="utf-8") as file:
        for item in islice(dataset, limit):

            question_id = str(item["question_id"])
            image_name = f"{split_name}_{question_id}.png"
            image_path = IMAGE_DIR / image_name

            image = item["image"]

            if not isinstance(image, Image.Image):
                raise TypeError(
                    f"Unexpected image type: {type(image)}"
                )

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

            count += 1

            if count % 100 == 0:
                print(f"Processed {count}/{limit}")

    print(f"Saved {count} records to {output_file}")


def main():
    for split_name, limit in LIMITS.items():
        download_split(split_name, limit)

    print("\nDOCVQA SAMPLE DOWNLOAD COMPLETED!")


if __name__ == "__main__":
    main()
