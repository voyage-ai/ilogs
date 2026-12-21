"""The one door from the runtime to the research code (research/compress, package ilogs_research).

The released coders never pass through it. Research options (per-archive gains and channel scales, vocabulary cuts, draft
heads, corpus n-gram drafts, tiled CDFs, ...) load their module here, so a pip install without the research package fails
with a clear message instead of an ImportError deep in the engine.
"""
import importlib


def load(module):
    """ilogs_research.<module>, e.g. load("finetune.archive_gains")"""
    try:
        return importlib.import_module(f"ilogs_research.{module}")
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == "ilogs_research":
            raise RuntimeError(f"this option needs the ilogs research code (ilogs_research.{module}): install it from the repo with "
                               "`pip install -e research/compress`") from None
        raise
