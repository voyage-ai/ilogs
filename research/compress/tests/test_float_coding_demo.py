import math

from ilogs_research.float_coding_demo import PROBABILITIES, decode, encode


def test_short_messages_round_trip():
    # One float holds about 53 bits, so the demo only round-trips messages whose information content is well below that
    # (rare letters cost about 10 bits each); longer or rarer messages fail by design.
    total = sum(PROBABILITIES.values())
    for text in ["HELLO WORLD", "A", "ZZZ", "THE END", " "]:
        bits = sum(-math.log2(PROBABILITIES[c] / total) for c in text)
        assert bits < 50, (text, bits)
        assert decode(encode(text), len(text)) == text
