"""Download FineWeb sample parquet files (HuggingFaceFW/fineweb, sample/<name>) into data_root/data/fineweb_raw.
fw-1g / fw-10g / fw-46g come from sample/10BT (all 15 files, 30.6 GB parquet, 46.1 GB text);
fw-1t comes from the first 320 of the 510 files of sample/350BT (about 670 GB parquet, about 1 TB text).
Usage: HF_HOME=/data20/chandan.singh/cache/hf python scripts/download_fineweb.py --sample 350BT --files 320
"""
import argparse, os
from huggingface_hub import HfApi, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="10BT")
    ap.add_argument("--files", type=int, default=0, help="first N files in sorted order (0 = all)")
    a = ap.parse_args()
    fs = sorted(f.path for f in HfApi().list_repo_tree("HuggingFaceFW/fineweb", path_in_repo=f"sample/{a.sample}",
                                                       repo_type="dataset"))
    sel = fs[:a.files] if a.files else fs
    print(len(sel), sel[0], sel[-1], flush=True)
    snapshot_download("HuggingFaceFW/fineweb", repo_type="dataset", allow_patterns=sel, max_workers=16,
                      local_dir=os.path.join(HERE, "..", "data_root", "data", "fineweb_raw"))


if __name__ == "__main__":
    main()
