# Multimodal Document Intelligence and Visual Question Answering

## Project Overview
A multimodal document question-answering system combining OCR, hybrid document retrieval and a fine-tuned vision-language model.

## Technologies
- Python and PyTorch
- Qwen2.5-VL-3B-Instruct
- QLoRA and PEFT
- FAISS vector search
- BM25 keyword retrieval
- Sentence Transformers
- Streamlit
- CUDA

## Dataset
- Dataset: DocVQA
- Training records: 15,000
- Validation records: 200

## Model Fine-Tuning
- Base model: Qwen2.5-VL-3B-Instruct
- Method: QLoRA
- LoRA rank: 8
- LoRA alpha: 16
- Dropout: 0.05
- Quantization: 4-bit NF4
- Checkpoint: checkpoint-500

## Retrieval Architecture
1. OCR document text.
2. Generate semantic embeddings.
3. FAISS similarity search.
4. BM25 keyword retrieval.
5. Reciprocal Rank Fusion.
6. Pass retrieved evidence to the Qwen vision-language model.
7. Generate answers through Streamlit.

## Evaluation Results

| Metric | Result |
|---|---:|
| Validation samples | 200 |
| Exact Match | 68.50% |
| ANLS | 0.7353 |
| Average inference latency | 4.12 seconds |
| Total evaluation time | 14.18 minutes |

## Evaluation Files
- `evaluate.py`
- `evaluation_results.json`
- `evaluation_predictions.json`
- `EVALUATION_REPORT.md`

## Run the Application

Activate the environment:

```bash
source vqa_env/bin/activate
