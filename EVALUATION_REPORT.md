# Model Evaluation Report

## Model
- Base model: Qwen2.5-VL-3B-Instruct
- Fine-tuning: QLoRA
- Checkpoint: checkpoint-500
- Dataset: DocVQA validation set

## Evaluation Results

| Metric | Result |
|---|---:|
| Validation samples | 200 |
| Exact Match (EM) | 68.50% |
| Average Normalized Levenshtein Similarity (ANLS) | 0.7353 |
| Average inference latency | 4.12 seconds/question |
| Total evaluation time | 14.19 minutes |

## Evaluation Method
The model was evaluated using each validation question, its document image, and available OCR text. Exact Match and ANLS were calculated against the reference answers.

## Result Files
- evaluation_results.json
- evaluation_predictions.json

## Retrieval Index Analysis

- FAISS indexed documents: 3,772
- Validation images: 200
- Exact validation-image matches in retrieval index: 0

The retrieval index contains a separate document collection from the validation images. Therefore, retrieval Recall@K and retrieval accuracy cannot be calculated using direct validation-image matching. The model's reported EM and ANLS measure visual question answering, not retrieval accuracy.

## Conclusion

The fine-tuned Qwen2.5-VL-3B-Instruct model achieved 68.50% Exact Match and 0.7353 ANLS on 200 DocVQA validation samples, with an average inference latency of 4.12 seconds per question.
