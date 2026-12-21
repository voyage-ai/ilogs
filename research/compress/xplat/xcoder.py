"""Portable range coder for the cross-platform format (ilogs-int-v1): integer arithmetic only, so every platform with
Python integers gives the same bits.

A 32-bit binary range coder (E1/E2/E3 renormalization, as ilogs/native/range.c) over intervals [lo, hi) of a total of
2^30, with the interval scaled by (c * width) >> 30 instead of float64 (Fable's design: no float in the format).

    enc = Encoder(); enc.encode(lo, hi); ...; data = enc.finish()
    dec = Decoder(data); s = dec.decode(cdf)  # cdf: increasing int sequence, cdf[0] = 0, cdf[-1] = 2^30
"""
import numpy as np

TOTAL_BITS = 30
TOTAL = 1 << TOTAL_BITS
HALF, QUARTER, MAXIMUM = 1 << 31, 1 << 30, (1 << 32) - 1


def scaled(c, width):
    return (c * width) >> TOTAL_BITS


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending = 0, MAXIMUM, 0
        self.bits = bytearray()  # one byte per bit; packed in finish()

    def _emit(self, bit):
        self.bits.append(bit)
        if self.pending:
            self.bits.extend((1 - bit,) * self.pending)
            self.pending = 0

    def encode(self, lo, hi):
        if not 0 <= lo < hi <= TOTAL:
            raise ValueError("bad interval")
        width = self.high - self.low + 1
        a, b = scaled(lo, width), scaled(hi, width)
        if a >= b:
            raise ValueError("interval collapsed")
        self.high = self.low + b - 1
        self.low = self.low + a
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1); self.low -= HALF; self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1; self.low -= QUARTER; self.high -= QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        b = np.frombuffer(bytes(self.bits), dtype=np.uint8)
        return np.packbits(b).tobytes()  # zero padded; the decoder reads zeros past the end


class Decoder:
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        self.pos, self.low, self.high, self.code = 0, 0, MAXIMUM, 0
        for _ in range(32):
            self.code = 2 * self.code + self._bit()

    def _bit(self):
        b = int(self.bits[self.pos]) if self.pos < len(self.bits) else 0
        self.pos += 1
        return b

    def window(self):
        """(width, offset): a symbol s is the one with scaled(cdf[s], width) <= offset < scaled(cdf[s + 1], width)."""
        return self.high - self.low + 1, self.code - self.low

    def take(self, lo, hi):
        width = self.high - self.low + 1
        a, b = scaled(lo, width), scaled(hi, width)
        if a >= b or not a <= self.code - self.low < b:
            raise ValueError("code outside the interval: wrong model or corrupt data")
        self.high = self.low + b - 1
        self.low = self.low + a
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF; self.high -= HALF; self.code -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.low -= QUARTER; self.high -= QUARTER; self.code -= QUARTER
            else:
                break
            self.low, self.high, self.code = 2 * self.low, 2 * self.high + 1, 2 * self.code + self._bit()

    def decode(self, cdf):
        """The symbol whose interval holds the code, from an integer CDF (numpy int64 or list), consumed."""
        width, off = self.window()
        c = np.asarray(cdf, dtype=np.int64)
        s = int(np.searchsorted((c * width) >> TOTAL_BITS, off, side="right")) - 1  # c * width < 2^62
        self.take(int(c[s]), int(c[s + 1]))
        return s
