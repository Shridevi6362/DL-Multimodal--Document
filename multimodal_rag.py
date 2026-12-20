import os
import json
import faiss
import numpy as np
import torch

from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

INDEX_PATH = "vector_db/docvqa.index"
METADATA_PATH = "vector_db/metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

TOP_K = 5
RETRIEVAL_K = 50
RRF_K = 60

# ==========================================
# 2. LOAD RETRIEVAL COMPONENTS
# ==========================================

print("\nLoading FAISS index...")

index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Indexed documents:", len(metadata))

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("\nPreparing BM25...")

def tokenize(text):
    return text.lower().split()

corpus = [
    tokenize(item.get("ocr_text", ""))
    for item in metadata
]

bm25 = BM25Okapi(corpus)

# ==========================================
# 3. LOAD QWEN MODEL
# ==========================================

print("\nLoading Qwen processor...")

processor = AutoProcessor.from_pretrained(QWEN_MODEL)

print("\nLoading Qwen model...")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    QWEN_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("\nALL COMPONENTS LOADED SUCCESSFULLY!")

# ==========================================
# 4. HYBRID RETRIEVAL
# ==========================================

def retrieve_documents(question):

    print("\nRunning FAISS retrieval...")

    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    k = min(RETRIEVAL_K, index.ntotal)

    faiss_scores, faiss_indices = index.search(
        query_vector, k
    )

    print("Running BM25 retrieval...")

    bm25_scores = bm25.get_scores(tokenize(question))

    bm25_indices = np.argsort(bm25_scores)[::-1][:RETRIEVAL_K]

    # Reciprocal Rank Fusion
    rrf_scores = {}

    for rank, idx in enumerate(faiss_indices[0], start=1):
        if idx >= 0:
            rrf_scores[int(idx)] = (
                rrf_scores.get(int(idx), 0)
                + 1 / (RRF_K + rank)
            )

    for rank, idx in enumerate(bm25_indices, start=1):
        if bm25_scores[idx] > 0:
            rrf_scores[int(idx)] = (
                rrf_scores.get(int(idx), 0)
                + 1 / (RRF_K + rank)
            )

    results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return results[:TOP_K]


# ==========================================
# 5. IMAGE PATH RESOLUTION
# ==========================================

def resolve_image_path(path):

    if os.path.isabs(path) and os.path.exists(path):
        return path

    candidates = [
        path,
        os.path.join(
            "datasets/docvqa/full/images",
            os.path.basename(path)
        )
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"Document image not found: {path}"
    )


# ==========================================
# 6. QWEN ANSWER GENERATION
# ==========================================

def generate_answer(question, image_path, ocr_text):

    image = Image.open(image_path).convert("RGB")

    prompt_text = f"""
You are an expert document question-answering assistant.

Answer the user's question using the document image
and the OCR evidence.

OCR EVIDENCE:
{ocr_text[:12000]}

QUESTION:
{question}

Instructions:
1. Give a short and accurate answer.
2. Prefer information explicitly present in the document.
3. Do not invent information.
4. If the evidence is insufficient, say so.
"""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120
        )

    generated_tokens = output[
        :, inputs.input_ids.shape[1]:
    ]

    answer = processor.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return answer[0].strip()


# ==========================================
# 7. COMPLETE MULTIMODAL RAG PIPELINE
# ==========================================

def multimodal_rag(question):

    print("\n" + "=" * 65)
    print("MULTIMODAL DOCUMENT QUESTION ANSWERING")
    print("=" * 65)

    print("\nQuestion:", question)

    results = retrieve_documents(question)

    if not results:
        print("No relevant documents found.")
        return

    print("\nRETRIEVED DOCUMENTS")

    for rank, (idx, score) in enumerate(results, start=1):

        item = metadata[idx]

        print(f"\nRank: {rank}")
        print(f"RRF Score: {score:.6f}")
        print("Image:", item["image"])
        print("OCR:", item.get("ocr_text", "")[:250])

    # Select best retrieved document
    best_idx, best_score = results[0]

    best_item = metadata[best_idx]

    image_path = resolve_image_path(
        best_item["image"]
    )

    ocr_text = best_item.get("ocr_text", "")

    print("\nSelected document:", image_path)

    print("\nSending image and OCR evidence to Qwen...")

    answer = generate_answer(
        question,
        image_path,
        ocr_text
    )

    print("\n" + "=" * 65)
    print("FINAL ANSWER")
    print("=" * 65)

    print("\nQuestion:", question)
    print("Answer:", answer)
    print("\nEvidence image:", image_path)
    print("Retrieval RRF score:", round(best_score, 6))

    print("\n" + "=" * 65)


# ==========================================
# 8. INTERACTIVE QUESTION INPUT
# ==========================================

if __name__ == "__main__":

    print("\nMULTIMODAL DOCUMENT VQA SYSTEM")

    while True:

        question = input(
            "\nEnter your question (or type exit): "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("Exiting system...")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            multimodal_rag(question)

        except Exception as e:
            print("\nERROR:", str(e))
