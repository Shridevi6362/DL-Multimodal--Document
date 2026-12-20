
import json
import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------------------------------
# 1. Configuration
# ---------------------------------

INDEX_PATH = "vector_db/docvqa.index"
METADATA_PATH = "vector_db/metadata.json"

question = "What is the corporation name?"

target_image = (
    "datasets/docvqa/full/images/"
    "7e4c6e1937389ebe6ae076f798b10a1610bd592a.png"
)

TOP_K = 10
RRF_K = 60

# ---------------------------------
# 2. Load FAISS and metadata
# ---------------------------------

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Indexed pages:", len(metadata))

# ---------------------------------
# 3. Load embedding model
# ---------------------------------

print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------------
# 4. FAISS semantic retrieval
# ---------------------------------

print("\nRunning FAISS search...")

query_vector = model.encode(
    [question],
    normalize_embeddings=True,
    convert_to_numpy=True
).astype("float32")

faiss_scores, faiss_indices = index.search(
    query_vector, index.ntotal
)

# ---------------------------------
# 5. BM25 keyword retrieval
# ---------------------------------

print("Running BM25 search...")

def tokenize(text):
    return text.lower().split()

corpus = [
    tokenize(item.get("ocr_text", ""))
    for item in metadata
]

bm25 = BM25Okapi(corpus)

query_tokens = tokenize(question)

bm25_scores = bm25.get_scores(query_tokens)

bm25_indices = np.argsort(bm25_scores)[::-1]

# ---------------------------------
# 6. Reciprocal Rank Fusion
# ---------------------------------

print("Combining rankings using RRF...")

rrf_scores = {}

for rank, idx in enumerate(faiss_indices[0], start=1):
    if idx >= 0:
        rrf_scores[int(idx)] = (
            rrf_scores.get(int(idx), 0)
            + 1 / (RRF_K + rank)
        )

for rank, idx in enumerate(bm25_indices, start=1):
    rrf_scores[int(idx)] = (
        rrf_scores.get(int(idx), 0)
        + 1 / (RRF_K + rank)
    )

hybrid_results = sorted(
    rrf_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

# ---------------------------------
# 7. Display top results
# ---------------------------------

print("\n" + "=" * 65)
print("HYBRID RETRIEVAL - TOP 10 RESULTS")
print("=" * 65)

target_rank = None

for rank, (idx, score) in enumerate(
    hybrid_results[:TOP_K], start=1
):
    item = metadata[idx]

    print(f"\nRank: {rank}")
    print(f"RRF Score: {score:.6f}")
    print(f"Image: {item['image']}")
    print("OCR:", item.get("ocr_text", "")[:500])

for rank, (idx, score) in enumerate(hybrid_results, start=1):
    if metadata[idx]["image"] == target_image:
        target_rank = rank
        break

print("\n" + "=" * 65)

if target_rank:
    print("USA PETROLEUM PAGE RANK:", target_rank)
else:
    print("USA PETROLEUM PAGE NOT FOUND")

print("=" * 65)
print("HYBRID SEARCH COMPLETED")
