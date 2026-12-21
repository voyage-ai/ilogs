"""Earlier Aug-Linear pipeline of report 01, kept for the results it alone produced.

All of report 01's Table 4 and the main version are produced through the imodelsX API (pip install imodelsx>=1.1.0;
al/run_api.py, scripts/ilal01_api.sbatch), which replaces this code. These modules remain only for results the API
does not cover: Table 2's pooling grid (sum, mean, L2 and TF-IDF weighting of the n-gram embeddings, for
voyage-4-nano and Qwen3-Embedding-0.6B) and Sec. 3.2's off-the-shelf 4B/8B and 8B n-gram-bag runs.

ngrams.py (word n-gram counts per split) -> pretokenize.py (token ids) -> embed_ngrams.py (n-gram embeddings and
per-document sums) / finetune.py (document or n-gram-bag fine-tuning); scripts/legacy/ launches them.
"""
