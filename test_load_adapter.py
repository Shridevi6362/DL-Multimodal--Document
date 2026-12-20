import torch
from transformers import Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
ADAPTER_PATH = "checkpoints/docvqa_qlora"

print("Loading base Qwen model...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto"
)

print("Loading trained LoRA adapter...")

model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

print("\nSUCCESS: LoRA adapter loaded correctly!")
print("Adapter names:", list(model.peft_config.keys()))
print("GPU memory:", round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
