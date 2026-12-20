
import json
import torch
import random
from pathlib import Path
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

# Configuration
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
TRAIN_FILE = "lora_data/train.jsonl"

# Keep the original 20-step adapter safe
OUTPUT_DIR = "checkpoints/docvqa_qlora_full"

MAX_STEPS = 15000
SAVE_EVERY = 500
LEARNING_RATE = 2e-4
IMAGE_SIZE = 448
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

print("Loading training records...")

with open(TRAIN_FILE, encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

random.shuffle(records)

print("Training records:", len(records))
print("Maximum steps:", MAX_STEPS)

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(MODEL)

print("\nLoading 4-bit Qwen model...")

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

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
model.train()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE
)

def save_checkpoint(step):
    path = Path(OUTPUT_DIR) / f"checkpoint-{step}"
    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(path)
    processor.save_pretrained(path)

    with open(path / "training_state.json", "w") as f:
        json.dump({"completed_steps": step}, f)

    print(f"Checkpoint saved: {path}")

print("\nStarting full QLoRA training...")

optimizer.zero_grad(set_to_none=True)

running_loss = 0.0
completed_steps = 0

for step, record in enumerate(records[:MAX_STEPS], start=1):

    try:
        image = Image.open(record["image"]).convert("RGB")
        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))

        question = record["question"]
        answer = record["answer"]
        ocr_text = record.get("ocr_text", "")[:3000]

        user_message = {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Read the document and answer the question.\n"
                        "OCR text:\n" + ocr_text +
                        "\nQuestion: " + question
                    )
                }
            ]
        }

        full_messages = [
            user_message,
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}]
            }
        ]

        prompt_messages = [user_message]

        full_text = processor.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False
        )

        prompt_text = processor.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(full_messages)

        inputs = processor(
            text=[full_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )

        prompt_inputs = processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )

        prompt_length = prompt_inputs["input_ids"].shape[1]

        if not torch.equal(
            inputs["input_ids"][:, :prompt_length],
            prompt_inputs["input_ids"]
        ):
            raise ValueError("Prompt/full token alignment failed")

        inputs = inputs.to(model.device)

        labels = inputs["input_ids"].clone()
        labels[:, :prompt_length] = -100

        if inputs.get("attention_mask") is not None:
            labels[inputs["attention_mask"] == 0] = -100

        if not (labels != -100).any():
            raise ValueError("No answer tokens available")

        inputs["labels"] = labels

        outputs = model(**inputs)
        loss = outputs.loss

        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            1.0
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item()
        completed_steps += 1

        if step == 1 or step % 10 == 0:
            print(
                f"Step {step}/{MAX_STEPS} | "
                f"Loss: {loss.item():.4f} | "
                f"Average: {running_loss/completed_steps:.4f} | "
                f"GPU: {torch.cuda.memory_allocated()/1024**3:.2f} GB"
            )

        del inputs, prompt_inputs, outputs, loss, labels

        if completed_steps % SAVE_EVERY == 0:
            save_checkpoint(completed_steps)

    except torch.cuda.OutOfMemoryError:
        print("CUDA OUT OF MEMORY. Stopping training safely.")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        break

    except Exception as error:
        print(f"Error at record {step}: {error}")
        optimizer.zero_grad(set_to_none=True)
        continue

print("\nTraining finished.")

if completed_steps > 0:
    print("Completed steps:", completed_steps)
    print("Average loss:", round(running_loss / completed_steps, 4))

    print("\nSaving final adapter...")
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print("Final adapter saved:", OUTPUT_DIR)

else:
    print("No successful training steps.")

print(
    "GPU memory:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)
