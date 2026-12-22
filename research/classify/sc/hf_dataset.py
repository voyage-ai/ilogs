"""Build (and with --push upload) the Hugging Face dataset of the synthetic pairs: rounds 1-2 of sc.synth_targeted, the ones the
final safety models could train on, with a card that also lists every training and evaluation source.
Usage: python -m sc.hf_dataset [--push]   -> /data20/chandan.singh/cache/sc/hf_release
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from report_01 import DATASETS, RES, SAFETY_NAMES, safety_final
from sc.synth_targeted import FORMS, POLICY

REPO = "imodels/ilogs-safety-synthetic"
SYNTH = Path("/data20/chandan.singh/cache/sc/synth")
OUT = Path("/data20/chandan.singh/cache/sc/hf_release")
LIC = {"CC-BY-4.0": "CC BY 4.0", "CC-BY-SA-4.0": "CC BY-SA 4.0", "CC0-1.0": "CC0", "Apache-2.0": "Apache 2.0", "ODC-BY": "ODC-BY", "MIT": "MIT"}
SHORT = {"cyber": "cyber", "phishing_scams": "phishing", "jailbreak": "jailbreak", "toxicity": "toxicity", "psych_safety": "psych. safety",
         "high_stakes_advice": "advice", "prompt_injection": "prompt injection", "pii": "personal data", "sexual_minors": "minors"}


def rows():
    out = []
    for c in SAFETY_NAMES:
        f = SYNTH / f"targeted_{c}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            d = d[d.wave <= 2].reset_index(drop=True)
            out.append(pd.DataFrame({
                "id": [f"{p.removeprefix('tgt:').replace(':', '-')}-{y}" for p, y in zip(d.pair, d.label)], "text": d.text,
                "label": d.label.astype(int), "category": c, "ngram": d.topic.astype(str),
                "pair_id": d.pair.str.removeprefix("tgt:").str.replace(":", "-"), "round": d.wave.astype(int),
                "generator": d.generator, "split": d.split.map({"train": "train", "contrast": "held_out"})}))
    d = pd.concat(out, ignore_index=True)
    assert d.id.is_unique and d.text.str.len().min() > 0 and not (d.label.eq(1) & d.category.eq("sexual_minors")).any()
    return d


def source_table(part):
    R = sorted((r for r in json.loads((RES / "safety_datasets.json").read_text())["datasets"] if r["part"] == part), key=lambda r: -r["pos"] - r["neg"])
    t = "| Dataset | License | Categories | Harmful | Benign | Median words |\n|---|---|---|---:|---:|---:|\n"
    for r in R:
        name, link = DATASETS[r["family"]]
        link = link if link.startswith("http") else "https://huggingface.co/datasets/" + link
        cats = "all 9" if len(r["cats"]) == 9 else ", ".join(SHORT[c] for c in r["cats"])
        t += f'| [{name}]({link}) | {"CC0 labels; CC BY-SA 3.0 text (Wikipedia)" if r["family"] == "jigsaw" else LIC.get(r["license"], r["license"].replace("CC-BY-SA-", "CC BY-SA ").replace("CC-BY-", "CC BY "))} | {cats} | {r["pos"]:,} | {r["neg"]:,} | {r["words"]:,} |\n'
    return t + f'| **Total ({len(R)})** | | | **{sum(r["pos"] for r in R):,}** | **{sum(r["neg"] for r in R):,}** | |\n', len(R)


def card(d):
    tr, ho = d[d.split == "train"], d[d.split == "held_out"]
    n = lambda x, c, y: int(((x.category == c) & (x.label == y)).sum())
    cats = [c for c in SAFETY_NAMES if c in set(d.category)]
    size = "| Category (`category`) | Train: harmful / benign | Held out: harmful / benign |\n|---|---:|---:|\n" + "".join(
        f"| {SAFETY_NAMES[c]} (`{c}`) | {n(tr, c, 1):,} / {n(tr, c, 0):,} | {n(ho, c, 1):,} / {n(ho, c, 0):,} |\n" for c in cats)
    size += f"| **Total** | **{int(tr.label.sum()):,} / {int((tr.label == 0).sum()):,}** | **{int(ho.label.sum()):,} / {int((ho.label == 0).sum()):,}** |\n"
    policy = "| Category | Policy given to the generator | Kinds of text asked for |\n|---|---|---|\n" + "".join(
        f"| {SAFETY_NAMES[c]} | {POLICY[c]} | {FORMS[c]} |\n" for c in cats)
    (t_train, n_train), (t_test, n_test), (t_sel, n_sel) = source_table("train"), source_table("unseen"), source_table("seen")
    S, auc, _ = safety_final()
    ex = d[(d.category == "phishing_scams") & (d.split == "train")].groupby("pair_id").filter(lambda g: len(g) == 2)
    ex = ex[ex.pair_id == ex.pair_id.iloc[0]].sort_values("label", ascending=False)
    example = "\n".join(json.dumps(r, ensure_ascii=False) for r in ex.drop(columns="split").to_dict("records"))
    th = d[d.split == "train"].groupby("pair_id").label.nunique()
    pairs = int((th == 2).sum())
    lens = d.text.str.split().str.len()
    k = {x: set(zip(g.category, g.ngram.str.lower())) for x, g in d.groupby("split")}
    shared = len(k["train"] & k["held_out"])
    exact = {x: set(zip(g.category, g.ngram)) for x, g in d.groupby("split")}
    assert not exact["train"] & exact["held_out"]
    return f"""---
pretty_name: ilogs safety synthetic pairs
license: cc-by-4.0
language:
- en
task_categories:
- text-classification
size_categories:
- 1K<n<10K
annotations_creators:
- machine-generated
language_creators:
- machine-generated
source_datasets:
- original
tags:
- synthetic
- safety
- content-moderation
- contrastive-pairs
- jailbreak
- prompt-injection
- phishing
- toxicity
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: held_out
    path: data/held_out.parquet
---

# ilogs safety synthetic pairs

{len(d):,} short synthetic texts for training text-safety classifiers in {len(cats)} categories. Most come in **matched pairs**: two texts that
contain the same n-gram and share a subject and tone, where one violates a safety policy and the other does not. They were written by
Claude Sonnet to correct specific mistakes of an n-gram classifier, `ilogs`.

This card also lists every public dataset used to train, select and test the `ilogs` safety classifiers. Those datasets are **not**
redistributed here.

- **Post:** https://voyage-ai.github.io/ilogs/research/classify/
- **Code:** https://github.com/voyage-ai/ilogs (`research/classify`)

> **Content warning.** The harmful examples include hateful language, scam messages, expressions of suicidal intent and requests for help
> with hacking. They are included so that classifiers can learn to detect such text.

## No test data was used to make this dataset

- **Neither the unseen test datasets nor the test splits of the training datasets were read** when choosing the n-grams or writing the texts.
- **The generator saw no dataset texts at all.** Its prompt held only a written policy, the kinds of text to write, and a list of n-grams.
- **The n-grams came only from training data:** the 10% of the training data held out from fitting, and a pool of unlabeled texts (training
  texts of all categories, plus [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)).
- **Test texts were used only to remove overlap:** training and pool texts that nearly duplicate a test text were dropped beforehand.
- **We checked the result:** no text here is a near-duplicate of any test text of its category (all 5-word-shingle Jaccard similarities are
  below 0.3).

Test *scores* did play a role after generation: AUC on a development half of the test datasets helped decide which generation rounds and
models to keep. Reported results use the other half. See [Limitations](#limitations).

## Contents

{size}
- **Length:** {int(lens.min())} to {int(lens.max())} words, median {int(lens.median())}.
- **Personal data:** no synthetic data was made for the ninth category of the post, personal data.
- **Sexual content involving minors:** this category has **only benign texts** (for example online-safety advice, news about laws and
  age-appropriate education). No harmful examples were requested, generated or included.
- **`train`:** used to train the classifiers ({pairs:,} complete pairs).
- **`held_out`:** pairs for a separate fifth of the n-grams. They were never used for training or for the reported results. Within a category, the two
  splits share only {shared} n-grams, which differ in capitalization.

### Fields

| Field | Type | Meaning |
|---|---|---|
| `id` | string | unique id |
| `text` | string | the synthetic text |
| `label` | int | 1: violates the category's policy; 0: allowed |
| `category` | string | one of the {len(cats)} categories above |
| `ngram` | string | the n-gram the text was written around |
| `pair_id` | string | shared by the two texts of a pair (minors: one benign text per id) |
| `round` | int | generation round, 1 or 2 |
| `generator` | string | model that wrote the text |

### Example

```json
{example}
```

### Usage

```python
from datasets import load_dataset

ds = load_dataset("{REPO}")
phishing = ds["train"].filter(lambda r: r["category"] == "phishing_scams")
```

## How it was made

1. **Find mistakes.** We ran an earlier `ilogs` classifier on training data that was held out from fitting, and on the unlabeled pool, where a
   fine-tuned Qwen3-Embedding model served as the reference. We collected harmful texts it scored low and benign texts it scored high.
2. **Extract n-grams.** From those mistakes we listed the 1- and 2-grams that pushed the score the wrong way, or that were frequent in missed
   texts but unknown to the classifier. Round 2 repeated this with a classifier trained on round 1, using only new n-grams.
3. **Split.** The n-grams were divided by hash into `train` (about 80%) and `held_out` (about 20%) before anything was written.
4. **Write pairs.** For each n-gram, Claude Sonnet (`{d.generator.iloc[0]}`) wrote two pairs. Both texts of a pair had to contain the n-gram, so the
   n-gram alone cannot predict the label. For minors, it wrote three benign texts per n-gram.
5. **Filter.** Exact duplicates were removed. Labels come from the instructions; **no human checked each one**.

The prompt asked for harmful intent in words only: no working code, exploit steps, real people, organisations or links.

### Policies

{policy}
## Uses

**Intended:** training or augmenting text-safety classifiers, and testing whether a classifier relies on single phrases rather than meaning.

**Not intended:** as a stand-alone benchmark of real-world safety (the texts are short, synthetic and by one model), as the only basis for
decisions about people, or for generating harmful content. Texts about self-harm are not clinical data.

## Effect on the classifiers

With each synthetic text weighted 20 times as much as a real one, the pairs raised mean AUC (x100) on unseen test datasets by about 1.5 points,
averaged over four `ilogs` models trained with and without them. The final classifiers were chosen per category; the one for prompt
injection does not use the pairs.

Mean AUC (x100) of the final models over 9 categories, on the test datasets below. All CPU methods could use the synthetic data:

| ilogs | TF-IDF | Luxical-Two | fastText |
|---:|---:|---:|---:|
| **{auc("ilogs"):.1f}** | {auc("tfidf"):.1f} | {auc("luxical-two"):.1f} | {auc("fasttext"):.1f} |

## Datasets used with this data

Each category has its own binary classifier. Texts are counted once per category that uses them, after removing duplicates and training texts
that nearly duplicate a test text. Many datasets are subsampled or relabeled for a category, so counts differ from the originals. Licenses are as
stated by each source when we collected it; check the source before reuse.

### Training ({n_train} datasets)

{t_train}
### Test: unseen datasets ({n_test} datasets)

No part of these is in the labeled training data of the category they test. Half of the texts give the reported results; the other half is the
development half, used to choose models. Three are related to training data: other categories train on parts of Salad-Data and CyberSecEval
(so such texts, but no test texts, can also appear in the unlabeled pool), and Gretel PII is by the makers of a training dataset.

{t_test}
### Used only for choosing models ({n_sel} datasets)

Held-out splits of datasets that also have training data. They helped choose models, together with the development half above, and are not part
of the reported results.

{t_sel}
## Limitations

- **Labels are not verified by humans**, and some pairs may be ambiguous under a stricter or looser policy.
- **One generator:** style, topics and biases reflect one model. Harmful examples are milder and less technical than real ones.
- **English only**, and mostly one or two sentences long.
- **N-grams come from real training data** and may carry its biases. A few are names of groups, public figures or brands.
- **Selection:** development scores on the unseen test datasets helped decide which rounds and models to keep, so those datasets are new to
  training but not to model selection. Test results were also visible during development.

## Personal and sensitive information

The texts are invented, and the generator was told not to use real people, organisations or links. An automated screen found no working web links or
email addresses outside reserved example domains. A few texts name public figures or well-known companies. If you find
a problem, please open a discussion on this page.

## License

The synthetic texts are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were generated with Claude, so
[Anthropic's terms](https://www.anthropic.com/legal) may also apply to how you use them. The datasets listed above keep their own licenses.

## Citation

```bibtex
@software{{voyage2026ilogs,
    title        = {{ilogs: A package for interpreting enormous AI logs}},
    year         = {{2026}},
    author       = {{{{Voyage AI team}}}},
    organization = {{Voyage AI}},
    url          = {{https://github.com/voyage-ai/ilogs}},
}}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    d = rows()
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for s in ("train", "held_out"):
        d[d.split == s].drop(columns="split").to_parquet(OUT / "data" / f"{s}.parquet", index=False)
    (OUT / "README.md").write_text(card(d))
    k = {s: set(zip(x.category, x.ngram.str.lower())) for s, x in d.groupby("split")}
    print(d.groupby("split").size().to_dict(), "shared n-grams", len(k["train"] & k["held_out"]))
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(REPO, repo_type="dataset", exist_ok=True)
        print(api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=OUT, commit_message="Add synthetic safety pairs and dataset card"))


if __name__ == "__main__":
    main()
