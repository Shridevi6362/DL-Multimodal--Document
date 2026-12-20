import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto"
)

image_path = "datasets/docvqa/full/images/7e4c6e1937389ebe6ae076f798b10a1610bd592a.png"
image = Image.open(image_path).convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "What is the corporation name?"},
        ],
    }
]

prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

inputs = processor(
    text=[prompt],
    images=[image],
    padding=True,
    return_tensors="pt"
).to(model.device)

print("Generating answer...")

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=100)

answer = processor.batch_decode(
    output[:, inputs.input_ids.shape[1]:],
    skip_special_tokens=True
)

print("\nQUESTION: What is the corporation name?")
print("ANSWER:", answer[0])
