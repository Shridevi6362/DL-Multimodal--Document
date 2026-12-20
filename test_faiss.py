
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_PATH = "vector_db/docvqa.index"
METADATA_PATH = "vector_db/metadata.json"

question = "What is the corporation name?"

target_image = (
    "datasets/docvqa/full/images/"
    "7e4c6e1937389ebe6ae076f798b10a1610bd592a.png"
)

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

query_vector = model.encode(
    [question],
    normalize_embeddings=True,
    convert_to_numpy=True
).astype("float32")

# Search all indexed pages
scores, indices = index.search(query_vector, index.ntotal)

target_rank = None

print("\nTOP 10 RESULTS")
print("=" * 60)

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]), start=1
):
    if idx < 0:
        continue

    result = metadata[idx]

    if rank <= 10:
        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"Image: {result['image']}")

    if result["image"] == target_image:
        target_rank = rank
        target_score = score

print("\n" + "=" * 60)

if target_rank is not None:
    print("USA PETROLEUM PAGE FOUND")
    print("Rank:", target_rank)
    print("Similarity:", round(float(target_score), 4))
else:
    print("USA PETROLEUM PAGE NOT FOUND IN INDEX")

print("=" * 60)
