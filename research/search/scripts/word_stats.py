"""Would a word index fit agent logs? Distinct words per event, lists and dictionary on a sample (extrapolated by nothing: sample numbers as measured), and the share of the
agents' own searches that are whole words, several words, or pieces of words. Aggregates only. python scripts/word_stats.py --chunks DIR --queries FILE --out FILE [--gb 4]"""
import argparse, collections, glob, json, re
from multiprocessing import Pool
W = re.compile(rb'[A-Za-z0-9_]+')


def one(a):
    f, lim = a; df = collections.Counter(); ev = by = 0; gaps = 0; last = {}
    with open(f, 'rb') as h:
        for l in h:
            if by > lim: break
            t = json.loads(l)['text'].encode(); by += len(t); s = set(W.findall(t)); df.update(s)
            for w in s:  # bytes of a delta-coded list (7 bits per byte)
                g = ev - last.get(w, -1); last[w] = ev; gaps += 1 if g < 128 else 2 if g < 16384 else 3
            ev += 1
    return ev, by, gaps, df


if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument('--' + x, required=True) for x in ('chunks', 'queries', 'out')]; p.add_argument('--gb', type=float, default=4); a = p.parse_args()
    fs = sorted(glob.glob(a.chunks + '/*.jsonl')); ev = by = gp = 0; df = collections.Counter()
    with Pool(24) as q:
        for e, b, g, d in q.imap(one, [(f, a.gb * 1e9 / len(fs)) for f in fs]): ev += e; by += b; gp += g; df.update(d)
    post = sum(df.values()); single = sum(v == 1 for v in df.values()); dic = sum(len(w) for w in df)
    hexid = sum(bool(re.fullmatch(rb'(?=.*\d)[0-9a-f]{7,64}|\d{5,}|[A-Za-z0-9_]{33,}', w)) for w in df)
    c = collections.Counter(); n = 0
    for x in json.load(open(a.queries)):
        if x['cls'] == 'regex': continue
        for s in (x['alts'] or [x['q']]):
            s = s.encode().strip()
            if not s: continue
            n += 1; ws = W.findall(s); full = W.fullmatch(s)
            c['one whole word' if full and s in df else 'word-like, not a word of the sample' if full else 'several words' if len(ws) > 1 else 'one word with punctuation' if ws else 'punctuation only'] += 1
    r = {'sample_gb': by / 1e9, 'events': ev, 'words_per_event': post / ev, 'list_bytes_per_text_byte': gp / by, 'distinct_words': len(df), 'words_seen_once': single / len(df), 'dictionary_bytes_per_text_byte': (dic + 8 * len(df)) / by,
         'ids_and_numbers_share_of_words': hexid / len(df), 'search_pieces': n, 'pieces': {k: round(v / n, 3) for k, v in c.most_common()}}
    json.dump(r, open(a.out, 'w'), indent=1); print(json.dumps(r, indent=1))
