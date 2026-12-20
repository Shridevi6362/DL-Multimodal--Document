
import json
import re
import string

with open("validation_predictions.json", encoding="utf-8") as f:
    results = json.load(f)

def normalize(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def edit_distance(a, b):
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b)
            ))
        previous = current

    return previous[-1]

exact = 0
anls_total = 0

for item in results:
    expected = normalize(item["expected"])
    predicted = normalize(item["predicted"])

    if expected == predicted:
        exact += 1

    distance = edit_distance(expected, predicted)
    similarity = 1 - distance / max(len(expected), len(predicted), 1)

    if similarity < 0.5:
        similarity = 0

    anls_total += similarity

total = len(results)

print("\n===== VALIDATION METRICS =====")
print("Samples:", total)
print("Normalized Exact Matches:", exact)
print("Normalized Exact Match:", round(exact / total * 100, 2), "%")
print("ANLS:", round(anls_total / total, 4))
print("ANLS Percentage:", round(anls_total / total * 100, 2), "%")
