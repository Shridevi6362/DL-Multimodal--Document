
import json
import torch
from pathlib import Path
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from peft import PeftModel
from qwen_vl_utils import process_vision_info

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
ADAPTER_PATH = "checkpoints/docvqa_qlora"
VAL_FILE = "lora_data/validation.jsonl"

NUM_SAMPLES = 20
IMAGE_SIZE = 448

print("Loading validation data...")

with open(VAL_FILE, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

records = records[:NUM_SAMPLES]

print("Validation samples:", len(records))

print("Loading processor...")
processor = AutoProcessor.from_pretrained(BASE_MODEL)

print("Loading 4-bit base model...")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto"
)

print("Attaching LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

def predict(record):
    img = Image.open(record["image"]).convert("RGB")
    img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))

    question = record["question"]
    ocr_text = record.get("ocr_text", "")

    prompt = (
        "Answer the document question using the image and OCR evidence. "
        "Give only the answer.\n\n"
        f"OCR TEXT:\n{ocr_text[:3000]}\n\n"
        f"QUESTION: {question}"
    )

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt}
        ]
    }]

    text_input = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_input],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )

    inputs = inputs.to("cuda")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False
        )

    generated = output[:, inputs.input_ids.shape[1]:]

    answer = processor.batch_decode(
        generated,
        skip_special_tokens=True
    )[0].strip()

    return answer

results = []

print("\nStarting validation predictions...\n")

for i, record in enumerate(records, 1):
    try:
        prediction = predict(record)
        expected = record.get("answer", record["answers"][0])

        results.append({
            "question": record["question"],
            "expected": expected,
            "predicted": prediction
        })

        print(f"\nSample {i}/{len(records)}")
        print("Question :", record["question"])
        print("Expected :", expected)
        print("Predicted:", prediction)

    except Exception as e:
        print(f"\nError on sample {i}: {e}")

with open("validation_predictions.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nEvaluation finished.")
print("Successful predictions:", len(results))
print("Saved to validation_predictions.json")
print("GPU memory:", round(
    torch.cuda.memory_allocated() / 1024**3, 2
), "GB")
