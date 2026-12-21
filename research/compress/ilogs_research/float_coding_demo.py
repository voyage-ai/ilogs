"""Teaching demo of arithmetic coding with a fixed character model and a single float (from upstream gptzip's other/,
jxm 2024-06-24; github.com/jxmorris12/gptzip at commit 1c3a8e7).

The whole message maps to one number in [0, 1): each character narrows the interval in proportion to its probability.
A Python float holds about 53 bits, so this only round-trips short messages; ilogs.ArithmeticCoder does the same with
integer renormalization and an LM's probabilities, which works at any length.
  python -m ilogs_research.float_coding_demo "HELLO WORLD"
"""
import sys
from collections import OrderedDict

# English letter frequencies plus space, as in upstream (they sum to 1.003; _bounds normalizes them).
PROBABILITIES = OrderedDict({
    " ": 0.18,
    "A": 0.065, "B": 0.012, "C": 0.022, "D": 0.032, "E": 0.102, "F": 0.021, "G": 0.017,
    "H": 0.053, "I": 0.057, "J": 0.001, "K": 0.006, "L": 0.033, "M": 0.020, "N": 0.057,
    "O": 0.063, "P": 0.015, "Q": 0.001, "R": 0.050, "S": 0.054, "T": 0.075, "U": 0.023,
    "V": 0.008, "W": 0.018, "X": 0.001, "Y": 0.016, "Z": 0.001,
})


def _bounds(probabilities):
    """(low, high) cumulative bounds per character, normalized and computed once so encode and decode use identical floats.
    The upstream table sums to 1.003, so without normalizing, "Z" maps above 1 and never decodes."""
    total, out, cum = sum(probabilities.values()), {}, 0.0
    for char, p in probabilities.items():
        out[char] = (cum / total, (cum + p) / total)
        cum += p
    return out


def encode(text, probabilities=PROBABILITIES):
    """Return one float inside the interval that `text` maps to."""
    bounds, low, high = _bounds(probabilities), 0.0, 1.0
    for char in text:
        width = high - low
        lo, hi = bounds[char]
        low, high = low + width * lo, low + width * hi
    return (low + high) / 2


def decode(value, length, probabilities=PROBABILITIES):
    """Inverse of encode for a message of `length` characters."""
    bounds, low, high, out = _bounds(probabilities), 0.0, 1.0, []
    for _ in range(length):
        width = high - low
        for char, (lo, hi) in bounds.items():
            if low + width * lo <= value < low + width * hi:
                out.append(char)
                low, high = low + width * lo, low + width * hi
                break
    return "".join(out)


def main():
    text = (sys.argv[1] if len(sys.argv) > 1 else "HELLO WORLD").upper()
    value = encode(text)
    print(f"original: {text}\nencoded:  {value!r}\ndecoded:  {decode(value, len(text))}")


if __name__ == "__main__":
    main()
