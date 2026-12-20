import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

BASE = Path.home() / "Multimodal_Document_VQA"
INPUT = BASE / "datasets/docvqa/full/ocr/train_ocr.jsonl"
OUTPUT = BASE / "vector_db"

OUTPUT.mkdir(exist_ok=True)

print("Loading training records...")

# One entry per unique document page
pages = {}

with open(INPUT, encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        image = record["image"]

        if image not in pages and record.get("ocr_text", "").strip():
            pages[image] = {
                "image": image,
                "ocr_text": record["ocr_text"],
                "document_id": record.get("other_metadata", {}).get("doc_id"),
                "page_number": record.get("other_metadata", {}).get(
                    "ucsf_document_page_no"
                )
            }

documents = list(pages.values())

print("Unique document pages:", len(documents))

print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [d["ocr_text"][:4000] for d in documents]

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embeddings = np.asarray(embeddings, dtype="float32")

print("Building FAISS index...")

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, str(OUTPUT / "docvqa.index"))

with open(OUTPUT / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False)

print("\nFAISS DATABASE CREATED")
print("Indexed pages:", index.ntotal)
print("Embedding dimensions:", embeddings.shape[1])
