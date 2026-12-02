# NLI Contradiction Model Weights

This directory contains the tokenizer and model configuration for the fine-tuned RoBERTa cross-encoder (`RobertaForSequenceClassification`) trained on the DECODE contradiction dataset.

The full weights file (`model.safetensors`, ~476 MB, exceeding GitHub's 100 MB file limit) is not stored directly in this repository.

## How to Obtain `model.safetensors`

1. **Re-train from scratch:** Run [`notebooks/03_dialogue_nli/03_DECODE_Training_FINAL.ipynb`](../../notebooks/03_dialogue_nli/03_DECODE_Training_FINAL.ipynb) on Google Colab (requires the DECODE dataset) and copy the exported `model.safetensors` into this folder (`models/nli/model.safetensors`).
2. **Expected checkpoint metadata:**
   - Base architecture: `roberta-base` (`num_labels=2`: `0 = not_contradiction`, `1 = contradiction`)
   - Expected file size: `498,612,824` bytes
   - Expected SHA-256: `fcfd9583136ffc398dcc40bd3233d47240b389a6f7a49875fd3fc0be9e5e9664`
