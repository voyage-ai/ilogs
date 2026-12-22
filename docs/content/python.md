---
title: Python
---

# Python API

[Compress](#compress): `compress`, `decompress`, `compress_file`, `decompress_file`, `info`, `doctor`. [Classify](#classify): `classify`,
`load_classifier`, `train_classifier`. `import ilogs` is quick; models load when first used.

## Compress {#compress}

```python
import ilogs

blob = ilogs.compress(b"...")                 # bytes or str in, archive bytes out
data = ilogs.decompress(blob)                 # the original bytes, exactly
ilogs.compress_file("app.log")                # app.log.ilog (streams; any size)
ilogs.decompress_file("app.log.ilog")         # app.log
```

The first call loads the model onto the GPU; later calls in the same process reuse it. A process holds one model at a
time, so alternating between `"default"` and `"long"` reloads it.

### In memory

{{api:compress}}
{{api:decompress}}

### Files

{{api:compress_file}}
{{api:decompress_file}}

### Inspect and check

{{api:info}}
{{api:doctor}}

### Errors

{{api:FormatError}}
{{api:CoderMismatch}}

Missing files and existing outputs raise the usual `FileNotFoundError` and `FileExistsError`.

### Constants

{{api:DEFAULT_CODER}}

### Recipes

<details><summary>A progress bar with tqdm</summary>

```python
from tqdm import tqdm
import ilogs, os

src = "big.log"
with tqdm(total=os.path.getsize(src), unit="B", unit_scale=True) as bar:
    ilogs.compress_file(src, progress=lambda done, total: bar.update(done - bar.n))
```
</details>

<details><summary>Many files in one process</summary>

The model loads once per process, so loop in one process rather than calling the CLI per file:

```python
import glob, ilogs
for f in glob.glob("logs/*.log"):
    ilogs.compress_file(f, verify=True)
```
</details>

<details><summary>Several processes on one GPU</summary>

Use the `spawn` start method (or import and call ilogs only inside the workers): CUDA cannot be shared across `fork`, and
ilogs raises an error if a model loaded in the parent is used in a forked child.

Each process needs 12 GB of free GPU memory when it starts, then takes part of the free memory for its KV cache. To fit
more processes, cap each one with `ILOGS_GPU_GB` before importing ilogs; the archives do not change:

```python
import os
os.environ["ILOGS_GPU_GB"] = "8"
import ilogs
```
</details>

<details><summary>Check archives without a GPU</summary>

```python
import glob, ilogs
for f in glob.glob("*.ilog"):
    i = ilogs.info(f)
    print(f, ilogs.api.coder_label(i["coder"]), i["raw_bytes"], "->", i["archive_bytes"], "ratio", i["ratio"])
```
</details>

<details><summary>Handle bad archives</summary>

```python
try:
    data = ilogs.decompress(blob)
except ilogs.FormatError:
    ...   # not an archive, or truncated / corrupted
except ilogs.CoderMismatch:
    ...   # written with other weights: install the version that wrote it
```
</details>

## Classify {#classify}

```python
import ilogs

ilogs.classify("some text")                       # {category: score}
clf = ilogs.load_classifier("phishing")           # or a file you saved
clf = ilogs.train_classifier(texts, labels)       # your own
```

### Score text

{{api:classify}}
{{api:load_classifier}}
{{api:CATEGORIES}}

### Train

{{api:train_classifier}}

### The classifier object

{{api:Classifier}}

### Recipes {#classify-recipes}

<details><summary>Score a column of a data frame</summary>

```python
import pandas as pd, ilogs

df = pd.read_parquet("messages.parquet")
df["phishing"] = ilogs.classify(df["text"].tolist(), "phishing")["phishing"]
df.nlargest(20, "phishing")
```
</details>

<details><summary>Score the messages inside agent logs (JSON lines)</summary>

Score the text of each message, not the JSON around it:

```python
import json, ilogs

texts = [m["content"] for m in map(json.loads, open("session.jsonl")) if isinstance(m.get("content"), str)]
scores = ilogs.classify(texts, ["phishing", "pii"])
```
</details>

<details><summary>Threads and processes</summary>

Large lists are scored on all the CPU cores the process may use, without the GIL. A classifier is safe to share between threads, and works in
forked or spawned processes.
</details>
