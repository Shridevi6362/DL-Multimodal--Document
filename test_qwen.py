
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("Loading Qwen processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading Qwen model...")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True
)

print("\nQWEN MODEL LOADED SUCCESSFULLY")
print("GPU:", torch.cuda.get_device_name(0))
print("Allocated VRAM:", round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")
