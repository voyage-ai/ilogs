"""Aug-Linear vs Luxical 2.0. Force the private HF cache (the shared $HF_HOME is read-only for us)."""
import os

os.environ["HF_HOME"] = "/data20/chandan.singh/cache/aug-linear/hf_cache"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
