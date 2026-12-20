import json
import re
import time
import string
from pathlib import Path

import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import PeftModel
from qwen_vl_utils import process_vision_info

BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
ADAPTER_PATH = BASE_DIR / "checkpoints/docvqa_qlora_full/checkpoint-500"
VAL_PATH = BASE_DIR / "datasets/docvqa/validation.jsonl"

def normalize(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

def edit_similarity(a, b):
    a, b = normalize(a), normalize(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    similarity = 1 - previous[-1] / max(len(a), len(b))
    return similarity if similarity >= 0.5 else 0.0

def extract_ocr(value):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in ("text", "ocr_text", "value") and isinstance(item, str):
                if item.strip():
                    found.append(item.strip())
            else:
                found.extend(extract_ocr(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(extract_ocr(item))
    return "\n".join(dict.fromkeys(found))

print("Loading validation data...")
with open(VAL_PATH, encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

print(f"Validation samples: {len(records)}")
print("Loading QLoRA model...")

processor = AutoProcessor.from_pretrained(BASE_MODEL)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
model.eval()

predictions = []
em_scores = []
anls_scores = []
latencies = []
total_start = time.time()

for i, item in enumerate(records, 1):
    question = item["question"]
    references = item.get("answers", [])
    if isinstance(references, str):
        references = [references]

    image_path = BASE_DIR / item["image"]
    if not image_path.exists():
        print(f"Skipping missing image: {image_path}")
        continue

    ocr = extract_ocr(item.get("ocr_results", ""))[:3000]

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    "Answer the question using the document image and OCR text. "
                    "Give only the answer. Do not invent information.\n\n"
                    f"Question: {question}\n\nOCR text:\n{ocr}"
                ),
            },
            {"type": "image", "image": str(image_path)},
        ],
    }]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    start = time.time()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=128, do_sample=False
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.time() - start

    generated = output[:, inputs.input_ids.shape[1]:]
    prediction = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0].strip()

    em = float(any(normalize(prediction) == normalize(ref) for ref in references))
    anls = max(
        (edit_similarity(prediction, ref) for ref in references),
        default=0.0,
    )

    em_scores.append(em)
    anls_scores.append(anls)
    latencies.append(latency)

    predictions.append({
        "question_id": item.get("question_id"),
        "question": question,
        "references": references,
        "prediction": prediction,
        "exact_match": em,
        "anls": anls,
        "latency_seconds": latency,
    })

    print(
        f"[{i}/{len(records)}] EM={em:.0f} ANLS={anls:.3f} "
        f"time={latency:.2f}s | {prediction[:100]}"
    )

elapsed = time.time() - total_start
count = len(predictions)

metrics = {
    "evaluated_samples": count,
    "exact_match": sum(em_scores) / count if count else 0,
    "anls": sum(anls_scores) / count if count else 0,
    "average_inference_seconds": sum(latencies) / count if count else 0,
    "total_elapsed_seconds": elapsed,
}

(BASE_DIR / "evaluation_predictions.json").write_text(
    json.dumps(predictions, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
(BASE_DIR / "evaluation_results.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)

print("\n========== EVALUATION RESULTS ==========")
print(f"Samples evaluated : {count}")
print(f"Exact Match       : {metrics['exact_match']:.4f} ({metrics['exact_match']*100:.2f}%)")
print(f"ANLS              : {metrics['anls']:.4f}")
print(f"Average latency   : {metrics['average_inference_seconds']:.2f} seconds")
print(f"Total time        : {elapsed/60:.2f} minutes")
print("Saved: evaluation_results.json")
print("Saved: evaluation_predictions.json")
