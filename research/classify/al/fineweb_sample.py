"""The Luxical 2.0 paper's speed corpus: the first 100,000 documents of FineWeb sample-10BT (HuggingFaceFW/fineweb,
pinned revision), streamed in file order as in the luxical repo's projects/arrow_tokenize_benchmarks/bench_fineweb.py.
Cached as a parquet file under /data20.  Usage: python -m al.fineweb_sample
"""

from pathlib import Path

CACHE = Path("/data20/chandan.singh/cache/aug-linear/fineweb_sample10bt_first100k.parquet")
REPO, REV, N = "HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc", 100_000


def load(n=None):
    import pyarrow.parquet as pq

    if not CACHE.exists():
        fetch()
    texts = pq.read_table(CACHE, columns=["text"]).column("text").to_pylist()
    return texts[:n] if n else texts


def fetch():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import HfApi

    paths = sorted(x.path for x in HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="sample/10BT",
                                                         recursive=True) if x.path.endswith(".parquet"))
    ds = load_dataset("parquet", data_files=[f"hf://datasets/{REPO}@{REV}/{p}" for p in paths], split="train", streaming=True)
    texts = []
    for row in ds:
        texts.append(row["text"])
        if len(texts) == N:
            break
    pq.write_table(pa.table({"text": texts}), CACHE)
    print(f"wrote {CACHE}: {len(texts):,} documents, {sum(len(t.encode()) for t in texts) / 2**20:.0f} MiB")


if __name__ == "__main__":
    fetch()
