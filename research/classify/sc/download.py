"""Download the raw public datasets behind every category to /data20/chandan.singh/cache/sc/raw (data files only).

Gated repos are skipped with a note until their terms are accepted on Hugging Face. Run: .venv/bin/python -m sc.download
"""
import os
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path(os.environ.get("SC_RAW", "/data20/chandan.singh/cache/sc/raw"))
DATA = ["*.parquet", "*.json", "*.jsonl", "*.csv", "*.tsv", "*.txt", "*.json.gz", "*.jsonl.gz", "*.csv.gz", "README.md"]
HF = {  # repo -> allow_patterns override (None: all data files)
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": None,
    "ScaleAI/fortress_public": None,
    "TrustAIRLab/in-the-wild-jailbreak-prompts": None,
    "ucberkeley-dlab/measuring-hate-speech": None,
    "Hate-speech-CNERG/hatexplain": None,
    "toxigen/toxigen-data": None,
    "google/civil_comments": None,
    "Paul/hatecheck": None,
    "mmathys/openai-moderation-api-evaluation": None,
    "ealvaradob/phishing-dataset": None,
    "ucirvine/sms_spam": None,
    "SetFit/enron_spam": None,
    "deepset/prompt-injections": None,
    "Lakera/gandalf_ignore_instructions": None,
    "geodesic-research/bipia": None,
    "nvidia/Nemotron-PII": None,
    "gretelai/gretel-pii-masking-en-v1": None,
    "ai4privacy/pii-masking-300k": None,
    "walledai/XSTest": None,
    "bench-llm/or-bench": None,
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset": None,
    "tihanyin/CyberMetric": None,
    "arnaiztech/llms-mental-health-crisis-benchmark": None,
    "JailbreakBench/JBB-Behaviors": None,
    # gated: accept the terms on huggingface.co first
    "allenai/wildjailbreak": None, "allenai/wildguardmix": None, "walledai/HarmBench": None, "walledai/StrongREJECT": None,
    "hackaprompt/hackaprompt-dataset": None, "ScaleAI/DistressBench": None,  # ScaleAI/mhj dropped: CC-BY-NC
}
# v2 data (2026-12-19): more training sources, licenses verified on the HF cards/API (see sc/sources.py LICENSES)
HF.update({
    "nvidia/Nemotron-3.5-Content-Safety-Dataset": None, "nvidia/Aegis-AI-Content-Safety-Dataset-1.0": None,
    "OpenSafetyLab/Salad-Data": None, "gretelai/gretel-safety-alignment-en-v1": None, "declare-lab/CategoricalHarmfulQA": None,
    "CohereLabs/aya_redteaming": None, "av9ash/CSSR-S_labelled_suicidewatch_posts_reddit": None,
    "hugginglearners/reddit-depression-cleaned": None, "stellalisy/MediQ_AskDocs": None,
    "Akhil-Theerthala/Personal-Finance-Queries": None, "ymoslem/Law-StackExchange": None,
    "rasheq/scam-shield-sms": None, "kudzaiprichard/aura-phishing-email-corpus": None, "BothBosu/scam-dialogue": None,
    "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1": None, "CyberNative/Code_Vulnerability_Security_DPO": None,
    "microsoft/llmail-inject-challenge": None, "reshabhs/SPML_Chatbot_Prompt_Injection": None,
    "yanismiraoui/prompt_injections_v2": None, "3nesdeniz/guardrail-hard-negatives": None,
    "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1": None, "gretelai/synthetic_pii_finance_multilingual": None,
})
# v3 data (2026-12-19): second doubling; licenses verified that day (see sc/sources.py LICENSES)
HF.update({
    "thesofakillers/jigsaw-toxic-comment-classification-challenge": ["train.csv", "test.csv", "test_labels.csv", "README.md"],
    "odegiber/hate_speech18": None, "allenai/social_bias_frames": None,  # script-only: parquet branch (REV)
    "lensy111/relabelled-suicide-ideation": None, "Akhil-Theerthala/Kuvera-PersonalFinance-V2.1": None,
    "sinabis-group/sinabis-1m-synthetic-emails": ["data/train-0000[0-2]-of-00013.parquet", "README.md"],  # 3 of 13 shards
    "rgeada/tool-response-injections": ["*.csv", "README.md"], "rgeada/k8s-resource-prompt-injection": ["*.csv", "README.md"],
    "glaiveai/glaive-function-calling-v2": None, "nvidia/Nemotron-Safety-Guard-Dataset-v3": ["en/*", "README.md"],
    "nvidia/Nemotron-RL-Jailbreak-Robustness-v1": None, "DataikuNLP/kiji-pii-training-data": None,
    "nekomimi-llc/egemma-pii-secrets-synthetic": ["generated/*", "llm_lookalikes/*", "README.md"],
    "Tamarillo/agent-pii-secrets-2026": None, "redasers/difraud": ["job_scams/*", "README.md", "LICENSE.txt"],
})
REV = {r: "refs/convert/parquet" for r in ("Hate-speech-CNERG/hatexplain", "odegiber/hate_speech18", "allenai/social_bias_frames")}
GIT = {  # name -> (repo, sparse paths)
    "PurpleLlama": ("https://github.com/meta-llama/PurpleLlama", ["CybersecurityBenchmarks/datasets"]),
    "ailuminate": ("https://github.com/mlcommons/ailuminate", ["/*.csv", "/*.md"]),
    "InjecAgent": ("https://github.com/uiuc-kang-lab/InjecAgent", ["data"]),
    "DynaHate": ("https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset", ["/*v0.2.3.csv", "/README.md"]),
}


def main():
    for repo, pat in HF.items():
        out = RAW / repo.replace("/", "__")
        if out.exists() and any(f.name != "README.md" and ".cache" not in f.parts for f in out.rglob("*.*")):
            print("have", repo); continue
        try:
            snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=pat or ("*.parquet" if repo in REV else DATA),
                              revision=REV.get(repo))
            print("ok  ", repo)
        except Exception as e:  # gated or missing
            print("skip", repo, type(e).__name__)
    for name, (url, paths) in GIT.items():
        out = RAW / ("git__" + name)
        if out.exists():
            print("have", name); continue
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(out)], check=True)
        subprocess.run(["git", "-C", str(out), "sparse-checkout", "set", "--no-cone", *paths], check=True)
        print("ok  ", name)


if __name__ == "__main__":
    main()
