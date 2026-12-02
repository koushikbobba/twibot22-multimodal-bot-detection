# 03_Dialogue_Contradiction_Module_NLI

Study the files in number order.

| # | File | What it does |
|---|---|---|
| 01 | `01_DECODE_Inspect_Dataset.ipynb` | Inspects the DECODE files and their fields before extraction. |
| 02 | `02_DECODE_Preprocessing_FINAL.ipynb` | Preprocessing: same-speaker premise–hypothesis pairs (94,777 / 13,549 / 14,441) and the 764 Human-Bot dialogues. |
| 03 | `03_DECODE_Training_FINAL.ipynb` | Training: RoBERTa cross-encoder with a 2-way head, 4 epochs, threshold 0.94 (93.4% pair accuracy, macro-F1 0.879). |
| 04 | `04_DECODE_Encoder_Ablation_Cross_vs_Bi.ipynb` | Why a cross-encoder: compared with a bi-encoder and a hybrid, plus CPU latency. |
