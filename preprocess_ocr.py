import json
from pathlib import Path
from tqdm import tqdm

BASE = Path.home() / "Multimodal_Document_VQA"
DATA = BASE / "datasets/docvqa/full"
OUT = DATA / "ocr"

OUT.mkdir(parents=True, exist_ok=True)

for split in ["train", "validation", "test"]:

    input_file = DATA / f"{split}.jsonl"
    output_file = OUT / f"{split}_ocr.jsonl"

    processed = 0

    with open(input_file, encoding="utf-8") as source, \
         open(output_file, "w", encoding="utf-8") as target:

        for line in tqdm(source, desc=split):

            record = json.loads(line)
            ocr = record.get("ocr_results") or {}

            lines = []

            for page_line in ocr.get("lines", []):
                text = page_line.get("text", "")
                if text:
                    lines.append(text)

            record["ocr_text"] = "\n".join(lines)

            target.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            processed += 1

    print(f"{split}: {processed} records processed")

print("OCR PREPROCESSING COMPLETED")
