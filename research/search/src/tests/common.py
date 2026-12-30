"""What the tests share: the paths of search.py and of the built module (ILOGS_BUILD), and the text of all events."""

import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ilogs_search", os.environ.get("ILOGS_BUILD", "build")))
sys.path.insert(0, os.path.join(HERE, ".."))


def events(ix):
    """the text of every event of an ilogs_search.Index, in the order of their ids"""
    return [d for s in range(ix.num_shards) for d in ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]]
