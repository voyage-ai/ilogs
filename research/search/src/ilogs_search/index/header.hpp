// hdr.bin: the sizes of a segment's text index and what backward search needs from every byte. The layout is fixed
// (it is read as one struct); fields of earlier layouts that no index uses any more keep their place.
#pragma once
#include "core/format.hpp"

namespace ilogs_search {

constexpr u64 MAGIC = 0x3178736674737866ULL;  // "fxstfsx1"
struct Header {
    u64 magic = MAGIC;
    u64 n = 0;                    // bytes of the text, with the final sentinel
    u64 s = 32;                   // a text position is stored for every s-th byte of the text
    u64 sb = 5;                   // bytes per stored position
    u64 ndocs = 0;                // events
    u64 nlines = 0;               // rows per block of the BWT (0: 1024)
    u64 C[257] = {};              // C[c] = bytes of the text that are smaller than c
    u64 code[256] = {};           // c
    uint32_t code_len[256] = {};  // 2 if byte c occurs, else 0
    uint32_t nnodes = 0;
    uint32_t samp_mode = 0;  // 1: positions k * s, in the order of their rows. Nothing else is read
    struct {
        u64 off, len;
        int32_t child[2];
    } unused_nodes[256];
    uint32_t arity = 2;  // 1: the BWT is stored in runs (bwt.hpp). Nothing else is read
    int32_t unused_child4[256][4] = {};
    int32_t unused_child16[4095] = {};
    uint32_t format = FORMAT;  // format.hpp; 0 in older indexes
    uint32_t samp_unit = 1;  // samp.bin holds position / samp_unit
    uint32_t rl_marks = 0;   // 1: every block of the BWT starts with the sampled rows among its rows
};
static_assert(sizeof(Header) == 31824, "hdr.bin");

}  // namespace ilogs_search
