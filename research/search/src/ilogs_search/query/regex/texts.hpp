// Runner, the candidates of an expression whose texts lie on a disk (included by query.hpp after order.hpp). Read one
// after another, each text costs a wait, and asked for ahead most of a long text is read in vain, as a match is often
// near its begin. So many events are looked at together, in rounds: where their lists of 3 bytes are, the lists, where
// the texts start, then the first bytes in which each can match. Those that are not decided by them are looked at again
// with GROW times as much from where they stopped. The pages of a round are asked for in the order of the file,
// neighbors as one read.
#pragma once
#include "query/regex/order.hpp"

namespace ilogs_search {

struct RxTexts {
    typedef RxGate::Spans Spans;
    // bytes of a long text that are asked for first (4 pages take the system as long as one more call), and how many
    // times as many in each round after
    static constexpr u64 FIRST = 16384, GROW = 4;
    struct Item {
        const u8* p = nullptr;  // the text
        u64 len = 0, to = 0;    // whole expressions: a match ends before `to`
        u32 d = 0;              // the event
        bool one = false;       // of one part, which is read whole
        bool back = false;      // the pieces are looked for from the last one on
        std::vector<Spans> at;  // where each piece can be
        Spans have;             // the bytes that were asked for
        u32 y = 0;              // pieces (whole expressions: spans) that are done,
        u64 q = 0;              // and where the next one goes on
        u64 most = 0;           // bytes of the next round
        u64 asked = 0;          // so far

        // [from, to) that is there of the bytes around i: `back`: those that end at i
        u64 there(u64 i, bool back) const {
            for (auto& x : have)
                if (back ? x.first < i && i <= x.second : x.first <= i && i < x.second)
                    return back ? x.first : x.second;
            return i;
        }
        bool covers(const Spans& s, u64 z0, u64 z1) const {
            for (auto& x : s) {
                const u64 a0 = std::max<u64>(x.first, z0), e = std::min<u64>(x.second, z1);
                if (a0 < e && there(a0, false) < e)
                    return false;
            }
            return true;
        }
        void add(u64 b, u64 e, Round& r, const u8* p) {  // whole pages
            const u64 page = (u64)p & 4095;
            b = (b + page) & ~4095ULL;
            b = b > page ? b - page : 0;
            e = std::min<u64>(len, ((e + page + 4095) & ~4095ULL) - page);
            r.add(p + b, e - b);
            asked += e - b;
            have.push_back({b, e});
            std::sort(have.begin(), have.end());
            size_t k = 0;
            for (auto& x : have)
                if (k && have[k - 1].second >= x.first)
                    have[k - 1].second = std::max(have[k - 1].second, x.second);
                else
                    have[k++] = x;
            have.resize(k);
        }
        // asks for the next `most` bytes of the spans s from i on (back: that end at i)
        void ask(const Spans& s, u64 i, Round& r, const u8* p) {
            u64 left = most;
            most *= GROW;
            for (size_t j = 0; j < s.size() && left; j++) {
                const auto& x = s[back ? s.size() - 1 - j : j];
                u64 b = x.first, e = x.second;
                if (back) {
                    e = there(std::min(e, i), true);
                    if (e <= b)
                        continue;
                    b = std::max(b, e > left ? e - left : 0);
                } else {
                    b = there(std::max(b, i), false);
                    if (b >= e)
                        continue;
                    e = std::min(e, b + left);
                }
                left -= e - b;
                add(b, e, r, p);
            }
        }
    };
    enum Known { NO, YES, MORE };
    // The pieces of f in this order, as far as the text is there; as RxWalk::forward and backward
    static Known chain(RxWalk& f, Item& t, const u8* p, Round& r) {
        const u32 K = (u32)f.v.size();
        for (; t.y < K; t.y++) {
            const u32 y = t.back ? K - 1 - t.y : t.y;
            RxWalk::Piece& x = f.v[y];
            const Spans& S = t.at[y];
            const bool last = t.y && t.y == K - 1 && f.sure >> y & 1;  // it is known to be in the event:
            u64 found = ~0ULL;
            if (t.back) {
                const u64 n = x.lit->n;
                if (last) {  // not after the others, so before them
                    const u64 a = t.q >= n ? t.q - n + 1 : 0;
                    if (t.covers(S, a, t.len) && none(f, x, S, t.d, p, a, t.len, t.len))
                        return YES;
                }
                for (size_t j = S.size(); j-- > 0 && found == ~0ULL;) {
                    const u64 e = std::min<u64>(S[j].second, t.q);
                    if (S[j].first >= e)
                        continue;
                    const u64 a = std::max<u64>(S[j].first, t.there(e, true));
                    if (a < e)
                        found = x.lit->last(p, a, e, t.len);
                    if (found == ~0ULL && a > S[j].first) {
                        t.ask(S, t.q, r, p);
                        return MORE;
                    }
                }
                if (found == ~0ULL || found < x.gap)
                    return NO;
                t.q = found - x.gap;
            } else {
                const u64 q = t.q + x.gap;
                if (q > t.len)
                    return NO;
                if (last && x.most <= OVER) {
                    const u64 z = std::min(t.len, q + x.most - (x.lit ? 1 : 0));
                    if (t.covers(S, 0, z) && none(f, x, S, t.d, p, 0, z, t.len))
                        return YES;
                }
                for (size_t j = 0; j < S.size() && found == ~0ULL; j++) {
                    const u64 a = std::max<u64>(S[j].first, q);
                    if (a >= S[j].second)
                        continue;
                    const u64 e = std::min<u64>(S[j].second, t.there(a, false));
                    if (a < e)
                        found = f.end(x, t.d, p, a, e, t.len);
                    if (found == ~0ULL && e < S[j].second) {
                        t.ask(S, q, r, p);
                        return MORE;
                    }
                }
                if (found == ~0ULL)
                    return NO;
                t.q = found;
            }
        }
        return YES;
    }
    // no match of piece x in its spans between a and z
    static bool none(RxWalk& f, RxWalk::Piece& x, const Spans& S, u64 d, const u8* p, u64 a, u64 z, u64 len) {
        for (auto& s : S)
            if (std::max<u64>(s.first, a) < std::min<u64>(s.second, z) &&
                f.end(x, d, p, std::max<u64>(s.first, a), std::min<u64>(s.second, z), len) != ~0ULL)
                return false;
        return true;
    }
    // a whole expression: run(from, end of the starts, end of the match)
    template <class F> static Known whole(Item& t, const u8* p, Round& r, F run) {
        const Spans& S = t.at[0];
        for (; t.y < S.size(); t.y++) {
            const u64 a = S[t.y].first, e = S[t.y].second, z = t.there(a, false);
            if (z >= e) {  // where the match ends is not known, but it is seldom far
                if (run(a, e, t.to))
                    return YES;
                continue;
            }
            if (z > a && run(a, z, z))
                return YES;
            t.ask(S, a, r, p);
            return MORE;
        }
        return NO;
    }
    std::vector<Item> items, left;
    std::vector<Cand> c;
    std::vector<u32> of;  // per zone: its first one of c
    Round round;
};

// The zones 0 .. k - 1 (map(i, m): number of zone i and its events to look at). segs: the pieces that must follow each
// other, sure: those (bits) that all events hold; none: the expression of R as a whole. out(d): it matches.
template <class M, class F>
inline void Runner::read_texts(Work::Own& o, const std::vector<Seg>* segs, u32 sure, const Runner& R, size_t k, M map,
                               F out) const {
    static thread_local RxTexts X;
    const auto was = disk_reads();
    std::vector<Gate>& g = o.g;
    RxWalk* const f = segs ? o.f.get() : nullptr;
    if (f)
        f->sure = sure;
    else if (!o.t.dfa)
        o.t.dfa = Shared<RxDfa>::take(R.dfas, q.T, *R.q.rx->fw);
    Gate::Map m;
    for (const bool data : {false, true}) {
        for (size_t i = 0; i < k; i++) {
            const u64 z = map(i, nullptr);
            for (auto& x : g)
                if (x.on)
                    x.rx.ask(*G, z, data, X.round);
        }
        X.round.send();
    }
    // the parts of zone i where a match can be. false: none
    const auto zone = [&](size_t i) {
        const u64 z = map(i, m.data());
        for (auto& x : g) {
            x.st = G->starts + z * GW;
            if (x.on && !x.zone(z, m.data()))
                return false;
        }
        return true;
    };
    X.c.clear();
    X.of.clear();
    for (size_t i = 0; i < k; i++) {
        X.of.push_back((u32)X.c.size());
        if (!zone(i))
            continue;
        const u64 z = map(i, nullptr), *st = G->starts + z * GW;
        u64 d = G->first[z];
        for (u32 w = 0; w < GW; d += __builtin_popcountll(st[w++]))
            for (u64 v = m[w]; v; v &= v - 1) {
                X.c.push_back({d + __builtin_popcountll(st[w] & ((v & -v) - 1)), (u32)(64 * w + __builtin_ctzll(v))});
                X.round.add(&s.doc_start[X.c.back().d], 16);
            }
    }
    X.of.push_back((u32)X.c.size());
    X.round.send();
    // what of each text can have a match
    X.items.clear();
    RxGate::Spans at;
    for (size_t i = 0; i < k; i++) {
        bool known = false;
        for (u32 j = X.of[i]; j < X.of[i + 1]; j++) {
            const Cand& c = X.c[j];
            RxTexts::Item y;
            y.d = (u32)c.d;
            const u64 at0 = s.doc_start[c.d] + 1;  // (not by text(), which asks for all of a long text)
            const u8* const p = y.p = s.text.addr(at0);
            y.to = y.len = text_end(c.d) - at0;
            if (!known)
                g[0].st = G->starts + map(i, nullptr) * GW;
            const u32 u1 = g[0].end(c.u);
            y.one = u1 == c.u + 1;
            if (y.one)
                X.round.add(p, y.len);
            else {
                if (!known)
                    zone(i);
                known = true;
                bool all = true;  // pieces have a place where they can be
                for (auto& x : g) {
                    if (x.on)
                        x.rx.spans(c.d, c.u, u1, y.len, G->h->part, nullptr, at, f ? nullptr : &y.to);
                    else
                        at.assign(1, {0, y.len});
                    all = all && !at.empty();
                    y.at.push_back(at);
                }
                if (!all)
                    continue;
                y.back = f && f->from_end(y.len, RxTexts::FIRST);
                y.q = y.back ? y.len : 0;
                y.most = RxTexts::FIRST;
                y.ask(y.at[y.back ? y.at.size() - 1 : 0], y.back ? y.len : f ? f->v[0].gap : 0, X.round, p);
            }
            X.items.push_back(std::move(y));
        }
    }
    const auto run = [&](u32 d, const u8* p, u64 a, u64 e, u64 len, u64 z) {
        return R.rx_run(*o.t.dfa, d, p, a, e, len, z, o.t.seen);
    };
    while (!X.items.empty()) {
        X.round.send();
        X.left.clear();
        for (auto& y : X.items) {
            const u8* const p = y.p;
            RxTexts::Known r;
            if (!y.one)
                r = f ? RxTexts::chain(*f, y, p, X.round)
                      : RxTexts::whole(y, p, X.round, [&](u64 a, u64 e, u64 z) { return run(y.d, p, a, e, y.len, z); });
            else if (f)
                r = f->short_text(y.d, p, y.len) ? RxTexts::YES : RxTexts::NO;
            else
                r = run(y.d, p, 0, y.len, y.len, y.len) ? RxTexts::YES : RxTexts::NO;
            if (r == RxTexts::MORE) {
                X.left.push_back(std::move(y));
                continue;
            }
            if (r == RxTexts::YES)
                out(y.d);
            if (f && !y.one)
                f->took(y.back, y.asked);
        }
        X.items.swap(X.left);
    }
    if (disk_reads() - was < FEW_READS)
        o.skip = 15;
}

}  // namespace ilogs_search
