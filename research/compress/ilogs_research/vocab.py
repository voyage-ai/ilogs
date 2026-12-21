"""A smaller vocabulary for the coder (v9 co-design, report 01b): Qwen's byte-level BPE cut to its first N - 256 merges.

Qwen3's tokenizer has ids 0-255 for the bytes and id 256 + i for merge i, so keeping merges[:N - 256] gives a tokenizer
whose ids are the first N of the full one; every text still tokenizes (more tokens per byte). The coder then needs only
the first N rows of the LM head (softmax and CDF over N tokens). The cut tokenizer has no special tokens (a literal
"<|endoftext|>" in a text is coded as plain text); the coder's start input stays the full model's <|endoftext|> id. data/benchmarks/vocab_trunc.py measures tokens per byte, vocab_trunc_bits.py the ratio.
"""
import json
import os


def truncated(tok_json, n):
    """tokenizer.json (dict) -> tokenizers.Tokenizer with the first n - 256 merges."""
    from tokenizers import Tokenizer
    t = json.loads(json.dumps(tok_json))
    m = t["model"]
    assert all(m["vocab"][a + b] == 256 + i for i, (a, b) in enumerate(x.split(" ") for x in m["merges"][:n - 256]))
    m["merges"] = m["merges"][:n - 256]
    m["vocab"] = {k: v for k, v in m["vocab"].items() if v < n}
    t["added_tokens"] = []  # added tokens would be renumbered from n; every id must stay below n
    return Tokenizer.from_str(json.dumps(t))


def tokenizer(model, n):
    """transformers fast tokenizer of model dir `model`, cut to n tokens (n None: the full one)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    full = AutoTokenizer.from_pretrained(model)
    if not n:
        return full
    tj = json.load(open(os.path.join(model, "tokenizer.json")))
    return PreTrainedTokenizerFast(tokenizer_object=truncated(tj, int(n)))
