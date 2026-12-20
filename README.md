# Multimodal Document Intelligence and Visual Question Answering

<p align="center">
  <strong>An AI-powered system for understanding complex documents through visual question answering, OCR, semantic retrieval, and large vision-language models.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.16-ee4c2c?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-Qwen2.5--VL-yellow" alt="Transformers">
  <img src="https://img.shields.io/badge/PEFT-QLoRA-green" alt="PEFT">
  <img src="https://img.shields.io/badge/Vector%20Search-FAISS-orange" alt="FAISS">
  <img src="https://img.shields.io/badge/Interface-Streamlit-red?logo=streamlit" alt="Streamlit">
</p>

---

## Overview

**Multimodal Document Intelligence and Visual Question Answering** is a deep-learning project designed to answer natural-language questions about document images.

Traditional document-processing systems often depend on OCR and keyword matching. However, scanned documents, reports, forms, tables, and other visually complex documents require an understanding of both textual and visual information.

This project combines a fine-tuned vision-language model with a hybrid retrieval system to make document question answering more intelligent and context-aware.

The system integrates:

- **Qwen2.5-VL-3B-Instruct** for multimodal document understanding.
- **QLoRA fine-tuning** for parameter-efficient model adaptation.
- **OCR information** for extracting document text.
- **FAISS** for semantic vector retrieval.
- **BM25** for keyword-based retrieval.
- **Reciprocal Rank Fusion (RRF)** for combining retrieval results.
- **Streamlit** for an interactive user interface.

The goal is to build a practical document intelligence application that can understand document images and provide relevant answers to user questions.

## Key Features

| Feature | Description |
|---|---|
| Visual Question Answering | Answers questions about document images. |
| Multimodal Understanding | Uses visual and textual document information. |
| QLoRA Fine-tuning | Adapts a pretrained vision-language model efficiently. |
| OCR Integration | Uses extracted document text as additional context. |
| Semantic Search | Retrieves relevant documents using FAISS. |
| Keyword Search | Uses BM25 to identify keyword-related documents. |
| Hybrid Retrieval | Combines semantic and keyword rankings using RRF. |
| Interactive Interface | Provides a Streamlit-based application. |
| Model Evaluation | Measures Exact Match and ANLS performance. |

## System Architecture

```mermaid
flowchart TD
    A[Document Image] --> B[OCR and Text Extraction]
    A --> C[Visual Document Input]

    B --> D[Document Text Processing]
    D --> E[BM25 Keyword Search]
    D --> F[FAISS Vector Search]

    E --> G[Reciprocal Rank Fusion]
    F --> G

    H[User Question] --> I[Question Processing]
    G --> J[Relevant Retrieved Context]
    I --> K[Fine-tuned Qwen2.5-VL]
    J --> K
    C --> K

    K --> L[Generated Answer]
    L --> M[Streamlit Interface]
```

### Workflow

1. The user supplies a document image and a natural-language question.
2. OCR provides additional textual information from documents.
3. The retrieval component searches the document corpus.
4. FAISS retrieves semantically similar records.
5. BM25 retrieves keyword-relevant records.
6. Reciprocal Rank Fusion combines the retrieval rankings.
7. Relevant context is supplied to the question-answering pipeline.
8. The fine-tuned Qwen vision-language model generates an answer.
9. The result is displayed through the Streamlit interface.

**Note:** The standalone model evaluation and the hybrid retrieval pipeline are separate evaluation paths in the current implementation. The reported validation metrics below measure the fine-tuned model on the validation set, not end-to-end retrieval accuracy.

## Dataset

The project uses the **DocVQA (Document Visual Question Answering)** dataset.

DocVQA is designed to evaluate the ability of models to understand document images and answer questions based on their contents.

### Dataset preparation

| Component | Details |
|---|---|
| Dataset | DocVQA |
| Training records | 15,000 |
| Validation samples evaluated | 200 |
| Input | Document images and questions |
| Target | Ground-truth answers |
| Additional information | OCR text and document metadata |

The dataset preparation pipeline downloads, organizes, and processes document records for model training and evaluation.

Large datasets and intermediate files are excluded from GitHub to keep the repository lightweight.

## Model and Fine-tuning

### Base model

**Qwen/Qwen2.5-VL-3B-Instruct**

Qwen2.5-VL is a vision-language model capable of processing image and text inputs. It is used as the foundation for document understanding and visual question answering.

### Fine-tuning approach: QLoRA

The model is adapted using Quantized Low-Rank Adaptation (QLoRA).

Instead of updating every parameter in the original model, QLoRA trains lightweight LoRA adapter parameters while keeping the base model quantized.

### Configuration

| Parameter | Configuration |
|---|---|
| Base model | Qwen2.5-VL-3B-Instruct |
| Fine-tuning | QLoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Adapter checkpoint | `checkpoint-500` |

The trained adapter is stored separately from the original pretrained model.

## Hybrid Document Retrieval

The retrieval subsystem combines two complementary search approaches.

### 1. FAISS semantic retrieval

FAISS provides efficient similarity search over vector representations of document records.

It helps retrieve documents that are semantically related to a question, even when their wording differs.

### 2. BM25 keyword retrieval

BM25 is a traditional information-retrieval algorithm that scores documents based on keyword relevance.

It helps identify documents containing important terms from the question.

### 3. Reciprocal Rank Fusion

The system combines the rankings from FAISS and BM25 using Reciprocal Rank Fusion.

The RRF score can be expressed as:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) represents a document.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) is the document's rank in a retrieval system.
- \(k\) is a ranking constant.

This approach combines semantic and lexical relevance into a unified ranking.

### Retrieval configuration

- FAISS vector index: `vector_db/docvqa.index`
- Document metadata: `vector_db/metadata.json`
- Retrieval methods: FAISS + BM25
- Ranking strategy: Reciprocal Rank Fusion
- Retrieval corpus: 3,772 indexed records

## Experimental Results

The fine-tuned model was evaluated using 200 validation samples.

### Evaluation metrics

| Metric | Result |
|---|---:|
| Exact Match (EM) | **68.50%** |
| Average Normalized Levenshtein Similarity (ANLS) | **0.7353** |
| Average latency | **4.12 seconds/sample** |
| Total evaluation time | **14.18 minutes** |
| Evaluated samples | **200** |

### Performance interpretation

**Exact Match (EM)** measures the proportion of predictions that exactly match the normalized ground-truth answer.

**ANLS** measures answer similarity using normalized edit distance, allowing partial credit for answers that are close to the expected text.

The achieved ANLS of 0.7353 indicates that the generated answers often have substantial textual similarity to the reference answers, even when they do not match exactly.

### Evaluation artifacts

The evaluation pipeline generates:

- `evaluation_results.json` – aggregate evaluation metrics.
- `evaluation_predictions.json` – individual predictions and reference answers.
- `EVALUATION_REPORT.md` – experiment summary and evaluation findings.

These files provide reproducibility and help analyze model performance.

## Project Structure

```text
Multimodal_Document_VQA/
│
├── app.py
├── app_backup.py
│
├── train_qlora.py
├── resume_train_15k.py
├── prepare_lora_dataset.py
│
├── evaluate.py
├── evaluate_base.py
├── evaluate_qlora.py
├── calculate_metrics.py
│
├── build_faiss.py
├── hybrid_search.py
├── multimodal_rag.py
│
├── download_docvqa.py
├── download_full_docvqa.py
├── download_train_15k_v2.py
├── download_validation_test.py
│
├── preprocess_ocr.py
├── inspect_docvqa.py
├── check_ocr.py
├── verify_dataset.py
│
├── test_faiss.py
├── test_qwen.py
├── test_qwen_inference.py
├── test_load_adapter.py
├── test_training_step.py
│
├── evaluation_results.json
├── evaluation_predictions.json
├── EVALUATION_REPORT.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Important directories

The following directories are generated locally and are intentionally excluded from version control:

| Directory | Purpose |
|---|---|
| `datasets/` | Dataset images and annotations |
| `checkpoints/` | Fine-tuned model checkpoints and adapters |
| `vector_db/` | FAISS index and retrieval metadata |
| `hf_cache/` | Cached pretrained model files |
| `lora_data/` | Fine-tuning data |

## Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python environment.
- NVIDIA GPU recommended for model inference and fine-tuning.
- CUDA-compatible PyTorch installation.
- Git.
- Hugging Face access to the selected pretrained model.

### 1. Clone the repository

```bash
git clone https://github.com/chaitanya-m5/DL-Multimodal--Document.git
cd DL-Multimodal--Document
```

### 2. Create a virtual environment

```bash
python -m venv vqa_env
```

Activate on Linux/Ubuntu:

```bash
source vqa_env/bin/activate
```

### 3. Install dependencies

Install a PyTorch build compatible with your CUDA environment first.

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

**Important:** The `requirements.txt` lists the core packages, but does not pin every tested version. GPU, CUDA, PyTorch, and bitsandbytes compatibility should be checked for your system.

### 4. Prepare the dataset

Run the appropriate dataset preparation scripts:

```bash
python download_train_15k_v2.py
```

Prepare the validation data using:

```bash
python download_validation_test.py
```

The scripts create the required local dataset structure.

### 5. Prepare the fine-tuning data

```bash
python prepare_lora_dataset.py
```

### 6. Fine-tune the model

```bash
python train_qlora.py
```

For continuing an existing training run, use the resume-training script and its configured checkpoint.

### 7. Build the retrieval index

```bash
python build_faiss.py
```

### 8. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit in your browser.

**Note:** The training, retrieval, and application scripts require their respective datasets, model checkpoints, and vector index to be available locally. These large assets are not included in this GitHub repository.

## Evaluation

Run the model evaluation:

```bash
python evaluate.py
```

The evaluation script processes validation samples and generates the aggregate results and prediction files.

To inspect the metrics:

```bash
cat evaluation_results.json
```

To view the evaluation report:

```bash
cat EVALUATION_REPORT.md
```

## Technologies Used

| Technology | Role |
|---|---|
| Python | Core programming language |
| PyTorch | Deep-learning framework |
| Hugging Face Transformers | Vision-language model loading and inference |
| Qwen2.5-VL | Multimodal document understanding |
| PEFT | Parameter-efficient fine-tuning |
| QLoRA | Quantized adapter training |
| BitsAndBytes | 4-bit model quantization |
| FAISS | Vector similarity search |
| Sentence Transformers | Text embeddings |
| BM25 | Keyword-based retrieval |
| Streamlit | Interactive application |
| NumPy | Numerical processing |
| Pillow | Image processing |

## Challenges and Considerations

Some important engineering considerations in this project include:

- Managing GPU memory while loading a 3B vision-language model.
- Using 4-bit quantization to reduce model memory requirements.
- Preparing document images and OCR information for training.
- Combining semantic and keyword-based retrieval.
- Maintaining compatibility between CUDA, PyTorch, Transformers, and BitsAndBytes.
- Separating model evaluation from retrieval evaluation to avoid misleading performance claims.

The current validation results measure the fine-tuned model directly. A separate end-to-end retrieval evaluation is needed to measure retrieval recall and complete RAG performance.

## Future Enhancements

Potential improvements include:

- Increasing the number of training and validation samples.
- Evaluating on additional document types.
- Improving OCR quality and preprocessing.
- Adding table and layout-aware document understanding.
- Conducting end-to-end retrieval and generation evaluation.
- Comparing the base model with the fine-tuned model.
- Adding confidence estimation and answer explanations.
- Improving the Streamlit interface with document previews and retrieved-context visualization.

## Author

**Chaitanya**

GitHub: [@chaitanya-m5](https://github.com/chaitanya-m5)

Project Repository: [DL-Multimodal--Document](https://github.com/chaitanya-m5/DL-Multimodal--Document)

---

<p align="center">
  <strong>Multimodal Document Intelligence and Visual Question Answering</strong><br>
  Deep Learning • Computer Vision • Natural Language Processing • Information Retrieval
</p>
