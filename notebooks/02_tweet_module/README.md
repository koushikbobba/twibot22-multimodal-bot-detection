# 02_Tweet_Module

Study the files in number order.

| # | File | What it does |
|---|---|---|
| 01 | `01_Tweet_Preprocessing_FINAL.ipynb` | Preprocessing: two passes over the tweet file, 120 behaviour features, 24 sampled tweets per account encoded with MiniLM. |
| 02 | `02_Tweet_Training_FINAL.ipynb` | Training: gated-attention MIL network (15 = 5 folds × 3 seeds) + LightGBM, 50/50 ensemble, threshold 0.45 (AUC 0.668). |
