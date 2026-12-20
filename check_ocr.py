import json
from pathlib import Path

base = Path.home() / "Multimodal_Document_VQA"
file = base / "datasets/docvqa/full/ocr/train_ocr.jsonl"

with open(file, encoding="utf-8") as f:
    for i in range(3):
        record = json.loads(next(f))
        print("\nQUESTION:", record["question"])
        print("ANSWER:", record["answers"])
        print("OCR TEXT:", record["ocr_text"][:1000])
        print("-" * 60)
