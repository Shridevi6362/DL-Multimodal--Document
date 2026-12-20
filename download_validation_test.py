
import json
import hashlib
from pathlib import Path

from datasets import load_dataset
from PIL import Image

DATASET = "pixparse/docvqa-single-page-questions"

BASE = Path.home() / "Multimodal_Document_VQA"
OUT = BASE / "datasets/docvqa/full"
IMAGES = OUT / "images"

OUT.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)


def download_split(split):

    output_file = OUT / f"{split}.jsonl"

    existing = set()

    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            for line in f:
                try:
                    existing.add(
                        str(json.loads(line)["question_id"])
                    )
                except (json.JSONDecodeError, KeyError):
                    continue

    print(f"\nSplit: {split}")
    print("Already saved:", len(existing))

    dataset = load_dataset(
        DATASET,
        split=split,
        streaming=True
    )

    added = 0

    with open(output_file, "a", encoding="utf-8") as output:

        for item in dataset:

            qid = str(item["question_id"])

            if qid in existing:
                continue

            metadata = item.get("other_metadata") or {}
            original_name = metadata.get("image", qid)

            image_hash = hashlib.sha1(
                str(original_name).encode("utf-8")
            ).hexdigest()

            image_path = IMAGES / f"{image_hash}.png"

            image = item["image"]

            if not isinstance(image, Image.Image):
                raise TypeError(f"Invalid image for {qid}")

            if not image_path.exists():
                image.convert("RGB").save(image_path, format="PNG")

            record = {
                "question_id": qid,
                "question": item["question"],
                "answers": item["answers"],
                "data_split": item["data_split"],
                "image": str(image_path.relative_to(BASE)),
                "ocr_results": item["ocr_results"],
                "other_metadata": item["other_metadata"]
            }

            output.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )
            output.flush()

            existing.add(qid)
            added += 1

            if added % 100 == 0:
                print(
                    f"{split}: added {added}, "
                    f"total {len(existing)}",
                    flush=True
                )

    print(f"{split} completed. Total: {len(existing)}")


if __name__ == "__main__":
    download_split("validation")
    download_split("test")

    print("\nVALIDATION AND TEST DOWNLOAD COMPLETED")
