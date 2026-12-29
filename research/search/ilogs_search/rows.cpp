// ilogs_rows SHARD THREADS: writes rows.bin (rows.hpp) from the index alone, as ilogs_build2 does while it sorts
// (rows_table.hpp)
#include "rows_table.hpp"
using namespace ilogs_search;

// document of every row, by LF walks between the sampled positions (all of them, so every row is visited once)
static std::vector<uint32_t> row_docs(const Shard& s, int T) {
    const u64 n = s.h.n, U = s.h.s, unit = s.h.samp_unit;
    if (s.h.samp_mode != 1)
        throw std::runtime_error("events: needs text-order samples");
    std::vector<uint32_t> da(n);
    std::vector<u64> isa((n - 1) / U + 1);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 b = 0; b < (n >> 8) + 1; b++)
        for (u64 r = b << 8; r < std::min(n, (b + 1) << 8); r++) {
            u64 sl;
            if (s.sampled(r, sl))
                isa[get_sample(s.samp.p + sl * s.h.sb, s.h.sb) * unit / U] = r;
        }
    const int G = 48;
    // walk from row r of position p down to position stop (inclusive)
#pragma omp parallel for schedule(dynamic, 64) num_threads(T)
    for (u64 c = 0; c < (isa.size() + G - 1) / G; c++) {
        u64 row[G], pos[G], stop[G];
        uint32_t doc[G];
        int k = 0;
        for (u64 j = c * G; j < std::min<u64>(isa.size(), (c + 1) * G); j++) {
            row[k] = isa[j];
            pos[k] = j * U;
            stop[k] = j ? (j - 1) * U + 1 : 0;
            doc[k] = (uint32_t)s.doc_of(pos[k]);
            k++;
        }
        for (int i = 0; i < k; i++)
            da[row[i]] = doc[i];
        for (u64 step = 1; step < U; step++) {
            u8 ch[G];
            bool on[G];
            for (int i = 0; i < k; i++) {
                on[i] = pos[i] > stop[i];
                if (on[i] && s.h.arity == 1)
                    __builtin_prefetch(s.bwt.pointers + (row[i] >> s.bwt.block_shift));
            }
            if (s.h.arity == 1) {
                for (int i = 0; i < k; i++)
                    if (on[i])
                        s.bwt.fetch_block(row[i]);
                for (int i = 0; i < k; i++)
                    if (on[i]) {
                        ch[i] = s.bwt.sym(row[i]);
                        __builtin_prefetch(s.bwt.supers + (row[i] / RSB) * 256 + ch[i]);
                    }
                for (int i = 0; i < k; i++)
                    if (on[i]) {
                        row[i] = s.h.C[ch[i]] + s.bwt.rank(ch[i], row[i]);
                        __builtin_prefetch(&da[row[i]], 1);
                    }
            } else
                for (int i = 0; i < k; i++)
                    if (on[i])
                        row[i] = s.lf(row[i]);
            for (int i = 0; i < k; i++)
                if (on[i]) {
                    pos[i]--;
                    while (pos[i] < s.doc_start[doc[i]])
                        doc[i]--;
                    da[row[i]] = doc[i];
                }
        }
    }
    {  // positions after the last sample: from the terminator (the only 0xFA) back
        const u64 last = (isa.size() - 1) * U;
        u64 r = s.h.C[0xFA], p = n - 1;
        if (s.h.C[0xFB] - s.h.C[0xFA] != 1)
            throw std::runtime_error("events: terminator is not unique");
        while (p > last) {
            da[r] = (uint32_t)s.doc_of(std::min(p, n - 2));
            r = s.lf(r);
            p--;
        }
    }
    return da;
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    // the index is opened without the files that this program and the ones after it write
    setenv("ILOGS_NOROWS", "1", 1);
    setenv("ILOGS_NOSTARTS", "1", 1);
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    omp_set_num_threads(T);
    Shard s;
    s.open(dir, false);
    for (auto* r : {&s.wt, &s.samp, &s.doff})
        madvise(r->p, r->n, MADV_NORMAL);
    const std::vector<u32> da = row_docs(s, T);
    KeptEvents kept(s.h.n, s.h.ndocs);  // all of them
    const std::vector<u64> all(KeptEvents::BLOCK / 64, ~0ULL);
#pragma omp parallel
    {
        Memory::Part mem(kept.memory);
#pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < kept.blocks.size(); b++) {
            const u64 a = b * KeptEvents::BLOCK;
            kept.add(b, std::min(s.h.n - a, KeptEvents::BLOCK), &da[a], all.data(), mem);
        }
    }
    RowsBuilder b(s, kept);
    b.make();
    b.write(dir);
}
