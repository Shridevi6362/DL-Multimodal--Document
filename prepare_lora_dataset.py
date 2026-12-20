
import json
from pathlib import Path

DATASETS = {
    "train": "datasets/docvqa/full/train.jsonl",
    "validation": "datasets/docvqa/full/validation.jsonl",
}

OUTPUT_DIR = Path("lora_data")
OUTPUT_DIR.mkdir(exist_ok=True)


def extract_ocr(ocr_results):
    lines = ocr_results.get("lines", [])
    return "\n".join(
        line.get("text", "").strip()
        for line in lines
        if line.get("text", "").strip()
    )


for split, input_path in DATASETS.items():
    output_path = OUTPUT_DIR / f"{split}.jsonl"

    total = 0
    skipped = 0

    with open(input_path, encoding="utf-8") as source, \
         open(output_path, "w", encoding="utf-8") as output:

        for line in source:
            record = json.loads(line)

            question = record.get("question", "").strip()
            answers = record.get("answers", [])
            image = record.get("image", "")
            ocr_text = extract_ocr(record.get("ocr_results", {}))

            if not question or not answers or not image:
                skipped += 1
                continue

            if not Path(image).is_file():
                skipped += 1
                continue

            if isinstance(answers, str):
                answers = [answers]

            answers = [
                str(answer).strip()
                for answer in answers
                if str(answer).strip()
            ]

            if not answers:
                skipped += 1
                continue

            item = {
                "question_id": record.get("question_id"),
                "image": image,
                "question": question,
                "answers": answers,
                "answer": answers[0],
                "ocr_text": ocr_text,
            }

            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            total += 1

    print(f"\n{split.upper()} DATASET")
    print("Prepared:", total)
    print("Skipped:", skipped)
    print("Saved:", output_path)

print("\nDataset preparation complete!")

