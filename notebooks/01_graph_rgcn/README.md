# 01_Graph_Module_RGCN

Study the files in number order.

| # | File | What it does |
|---|---|---|
| 01 | `01_Graph_Preprocessing_FINAL.ipynb` | Preprocessing: full 1M-node TwiBot-22 graph, 3 relations (following, followers, capped co-list), 40 tabular features + 384-d MiniLM description embeddings, official split. |
| 02 | `02_RGCN_Training_FINAL.ipynb` | Training: 2-layer RGCN, 3:1 human:bot resampling per epoch, logit-adjusted loss, 9 ablations, 5 seeds (AUC 0.769 ± 0.001, seed-averaged 0.772). |
