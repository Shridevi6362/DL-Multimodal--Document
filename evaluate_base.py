
import json
import torch
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from qwen_vl_utils import process_vision_info

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

with open("lora_data/validation.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f][:20]

processor = AutoProcessor.from_pretrained(BASE_MODEL)

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("Loading original Qwen model...")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto"
)

model.eval()

results = []

for i, record in enumerate(records, 1):
    img = Image.open(record["image"]).convert("RGB")
    img.thumbnail((448, 448))

    prompt = (
        "Answer the document question using the image and OCR evidence. "
        "Give only the answer.\n\n"
        f"OCR TEXT:\n{record.get('ocr_text', '')[:3000]}\n\n"
        f"QUESTION: {record['question']}"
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
    ).to("cuda")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False
        )

    generated = output[:, inputs.input_ids.shape[1]:]

    prediction = processor.batch_decode(
        generated,
        skip_special_tokens=True
    )[0].strip()

    expected = record.get("answer", record["answers"][0])

    results.append({
        "question": record["question"],
        "expected": expected,
        "predicted": prediction
    })

    print(f"\n{i}/20")
    print("Expected :", expected)
    print("Predicted:", prediction)

with open("base_predictions.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nBase model evaluation completed!")
print("Saved: base_predictions.json")
