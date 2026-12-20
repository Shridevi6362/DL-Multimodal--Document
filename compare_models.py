
import json
import re
import string

def normalize(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def edit_distance(a, b):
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
    return previous[-1]

def calculate(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)

    exact = 0
    anls = 0

    for item in results:
        expected = normalize(item["expected"])
        predicted = normalize(item["predicted"])

        if expected == predicted:
            exact += 1

        distance = edit_distance(expected, predicted)
        similarity = 1 - distance / max(
            len(expected), len(predicted), 1
        )
        anls += similarity if similarity >= 0.5 else 0

    total = len(results)
    return exact / total * 100, anls / total * 100

base_em, base_anls = calculate("base_predictions.json")
lora_em, lora_anls = calculate("validation_predictions.json")

print("\n========== MODEL COMPARISON ==========")
print(f"{'Metric':<25}{'Base Qwen':>12}{'QLoRA':>12}")
print("-" * 49)
print(f"{'Exact Match (%)':<25}{base_em:>12.2f}{lora_em:>12.2f}")
print(f"{'ANLS (%)':<25}{base_anls:>12.2f}{lora_anls:>12.2f}")
print("-" * 49)
print(f"EM improvement: {lora_em-base_em:+.2f} percentage points")
print(f"ANLS improvement: {lora_anls-base_anls:+.2f} percentage points")
