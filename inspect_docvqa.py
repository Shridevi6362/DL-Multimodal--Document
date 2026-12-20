from datasets import load_dataset

DATASET = "pixparse/docvqa-single-page-questions"

print("Loading DocVQA training sample...")

ds = load_dataset(
    DATASET,
    split="train",
    streaming=True
)

sample = next(iter(ds))

print("\nDATASET FIELDS:")
print(list(sample.keys()))

print("\nQUESTION:")
print(sample["question"])

print("\nANSWERS:")
print(sample["answers"])

print("\nQUESTION ID:")
print(sample["question_id"])

print("\nIMAGE INFORMATION:")
print(type(sample["image"]))

if isinstance(sample["image"], dict):
    print("Image keys:", sample["image"].keys())
    print("Image bytes available:", sample["image"].get("bytes") is not None)

print("\nOCR INFORMATION:")
print(sample["ocr_results"].keys())

print("\nMETADATA:")
print(sample["other_metadata"])

print("\nDATASET INSPECTION SUCCESSFUL")
