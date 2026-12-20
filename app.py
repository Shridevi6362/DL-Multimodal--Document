
import json
from pathlib import Path

import streamlit as st
import faiss
import numpy as np
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from peft import PeftModel
from qwen_vl_utils import process_vision_info

# -------------------------------
# Configuration
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

INDEX_PATH = BASE_DIR / "vector_db/docvqa.index"
METADATA_PATH = BASE_DIR / "vector_db/metadata.json"

st.set_page_config(
    page_title="Multimodal Document VQA",
    page_icon="📄",
    layout="wide"
)

# -------------------------------
# Load retrieval components
# -------------------------------

@st.cache_resource
def load_system():

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    corpus = [
        item.get("ocr_text", "").lower().split()
        for item in metadata
    ]

    bm25 = BM25Okapi(corpus)

    return index, metadata, model, bm25


# -------------------------------
# Hybrid retrieval
# -------------------------------

def retrieve_documents(question, index, metadata, model, bm25):

    query_vector = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    semantic_scores, semantic_indices = index.search(
        query_vector, index.ntotal
    )

    keyword_scores = bm25.get_scores(
        question.lower().split()
    )

    keyword_indices = np.argsort(keyword_scores)[::-1]

    rrf_scores = {}

    for rank, idx in enumerate(semantic_indices[0], start=1):
        if idx >= 0:
            rrf_scores[int(idx)] = (
                rrf_scores.get(int(idx), 0)
                + 1 / (60 + rank)
            )

    for rank, idx in enumerate(keyword_indices, start=1):
        rrf_scores[int(idx)] = (
            rrf_scores.get(int(idx), 0)
            + 1 / (60 + rank)
        )

    results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        (metadata[idx], score)
        for idx, score in results[:5]
    ]



# -------------------------------
# QLoRA model loading
# -------------------------------

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
ADAPTER_PATH = BASE_DIR / "checkpoints/docvqa_qlora_full/checkpoint-500"

@st.cache_resource
def load_qa_model():

    processor = AutoProcessor.from_pretrained(BASE_MODEL)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto"
    )

    qa_model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH)
    )

    qa_model.eval()

    return qa_model, processor


# -------------------------------
# AI answer generation
# -------------------------------

def generate_answer(question, results):

    qa_model, processor = load_qa_model()

    content = [
        {
            "type": "text",
            "text": (
                "Answer the user's question using the following "
                "retrieved document evidence. Examine the images "
                "and OCR carefully. If the evidence is insufficient, "
                "say so. Do not invent information.\n\n"
                f"Question: {question}\n\n"
                "Retrieved OCR evidence:\n"
            )
        }
    ]

    for rank, (item, score) in enumerate(results[:3], start=1):

        ocr = item.get("ocr_text", "")[:1500]

        content.append({
            "type": "text",
            "text": f"\nDocument {rank} OCR:\n{ocr}"
        })

        image_path = BASE_DIR / item["image"]

        if image_path.exists():
            content.append({
                "type": "image",
                "image": str(image_path)
            })

    messages = [
        {
            "role": "user",
            "content": content
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(qa_model.device)

    with torch.inference_mode():
        output = qa_model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )

    generated = output[:, inputs.input_ids.shape[1]:]

    answer = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )[0]

    return answer.strip()


# -------------------------------
# User interface
# -------------------------------

st.title("📄 Multimodal Document Intelligence")
st.caption(
    "Document Question Answering using OCR, "
    "FAISS and BM25 Hybrid Retrieval"
)

st.divider()

with st.sidebar:
    st.header("System Information")
    st.success("Dataset and OCR index")
    st.write("Embedding: all-MiniLM-L6-v2")
    st.write("Vector database: FAISS")
    st.write("Keyword retrieval: BM25")
    st.write("Fusion: Reciprocal Rank Fusion")

    st.info(
        "This initial interface retrieves relevant "
        "document pages and OCR evidence."
    )

st.subheader("Ask a question about the documents")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is the corporation name?"
)

search_button = st.button(
    "Search Documents",
    type="primary"
)

if search_button:

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Loading retrieval system..."):

                index, metadata, model, bm25 = load_system()

            with st.spinner("Searching document collection..."):

                results = retrieve_documents(
                    question,
                    index,
                    metadata,
                    model,
                    bm25
                )

            with st.spinner("Generating AI answer using QLoRA..."):
                answer = generate_answer(question, results)

            st.subheader("AI-Generated Answer")
            st.success(answer)


            st.divider()
            st.subheader("Retrieved Documents")

            for rank, (item, score) in enumerate(results, start=1):

                with st.container(border=True):

                    st.markdown(f"### Result {rank}")

                    col1, col2 = st.columns([1, 2])

                    with col1:
                        image_path = BASE_DIR / item["image"]

                        if image_path.exists():
                            st.image(
                                Image.open(image_path),
                                use_container_width=True
                            )
                        else:
                            st.warning("Document image unavailable.")

                    with col2:
                        st.metric(
                            "Hybrid RRF Score",
                            f"{score:.5f}"
                        )

                        st.markdown("**OCR Evidence**")

                        st.text(
                            item.get("ocr_text", "")[:2500]
                        )

                        st.caption(
                            f"Source: {item['image']}"
                        )

            st.success("Document retrieval completed.")

        except Exception as e:
            st.error(f"Error: {e}")

st.divider()

st.caption(
    "Research Project: Multimodal Visual Question "
    "Answering for Documents"
)
