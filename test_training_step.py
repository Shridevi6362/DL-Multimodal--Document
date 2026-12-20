
import json
import torch
from PIL import Image

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)

from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
    get_peft_model
)

from qwen_vl_utils import process_vision_info

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

# Load one training record
with open("lora_data/train.jsonl", encoding="utf-8") as f:
    record = json.loads(f.readline())

print("Question:", record["question"])
print("Answer:", record["answer"])

# Load and resize image to reduce GPU memory
print("\nLoading and resizing image...")

img = Image.open(record["image"]).convert("RGB")
img.thumbnail((448, 448))

print("Image size:", img.size)

# Prepare multimodal conversation
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {
                "type": "text",
                "text": (
                    "Read the document and answer the question.\n"
                    "OCR text:\n"
                    + record["ocr_text"]
                    + "\nQuestion: "
                    + record["question"]
                )
            }
        ]
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": record["answer"]}
        ]
    }
]

# Load processor
print("\nLoading processor...")
processor = AutoProcessor.from_pretrained(MODEL)

# Convert conversation into model inputs
print("Preparing image and text...")

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

image_inputs, video_inputs = process_vision_info(messages)

inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt"
)

# Load model in 4-bit
print("\nLoading quantized model...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL,
    quantization_config=quant_config,
    device_map="auto"
)

model.config.use_cache = False

# Prepare for QLoRA
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]
)

print("Attaching LoRA adapters...")
model = get_peft_model(model, lora_config)

model.print_trainable_parameters()
model.train()

# Move inputs to GPU
inputs = inputs.to("cuda")

# Forward pass test
inputs["labels"] = inputs["input_ids"].clone()

print("\nRunning low-resolution multimodal forward pass...")

outputs = model(**inputs)

print("\nSUCCESS!")
print("Training loss:", outputs.loss.item())

print(
    "GPU memory allocated:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

print(
    "GPU memory reserved:",
    round(torch.cuda.memory_reserved() / 1024**3, 2),
    "GB"
)
