"""Report 01b Sec. 10.5: the v14 probe engine (int-v3 on CUDA) and the plan for v16, a header per 1 GB chunk.

Reads data/benchmarks/results/v14_int (probe_<part>_<segment>.json from data/benchmarks/v14_probe_bench.py; intv3_check.json and
intv4_k4_check.json from data/benchmarks/intv3_check.py) and data/benchmarks/results/v16_gb (<set>.json from
data/benchmarks/gb_header_probe.py, CPU only).
"""
import json, os
from pathlib import Path

from ilogs_research.report_01b_v11 import _dd

B = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "results"
SETS = [("agenttrove", "AgentTrove (agent traces)"), ("swe_smith", "SWE-smith (agent traces)"), ("clp_logs", "CLP system logs"),
        ("heldout_agent", "held-out agent"), ("heldout_syslog", "held-out logs"),
        ("heldout_syslog_clean", "held-out logs, no template overlap")]
PARTS = {"pairlogs": "PairLogsLong", "enwik8": "enwik8"}


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def tab_probe(n):
    rows = ""
    for part in ("pairlogs", "enwik8"):
        for seg in (8192, 32768):
            r = _j(B / "v14_int" / f"probe_{part}_{seg}.json")
            if not r:
                continue
            a, b = r["v13"], r["v14probe"]
            ok = "yes" if a["roundtrip"] and b["roundtrip"] else "<b>no</b>"
            rows += (f"<tr><td>{PARTS[part]}</td><td>{seg:,}</td><td>{a['ratio']:.2f}</td><td>{b['ratio']:.2f} {_dd(b['ratio'], a['ratio'])}</td>"
                     f"<td>{a['zip_s']:.1f}</td><td>{b['zip_s']:.1f} {_dd(b['zip_s'], a['zip_s'], higher=False)}</td>"
                     f"<td>{a['unzip_s']:.1f}</td><td>{b['unzip_s']:.1f} {_dd(b['unzip_s'], a['unzip_s'], higher=False)}</td><td>{ok}</td></tr>")
    if not rows:
        return ""
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> The int-v3 engine for v14 (ilogs/engine/intv3.py) end to end against v13, '
            'with v13&rsquo;s coder settings, on one H100 in the same job (1 MB benchmark parts, minified; ratio = input / output '
            'bytes; zip and unzip in seconds, model load excluded, one run). The model is the provisional int-v3 probe: v12 remapped to '
            'the pruned vocabulary with an int8 head, static int8 inputs of the norms and attention output and int8 q, with no heal, '
            'so its ratio is not v14&rsquo;s. Parentheses: change against v13 (blue = better). Both engines also match their '
            'reference test vectors bit for bit (int-v3; the v15 K4 draft incl. a 16,384-token row on split-K attention). '
            'data/benchmarks/v14_probe_bench.py, jobs 2665743-2665744.</caption><thead><tr><th>part</th><th>segment</th>'
            '<th>ratio v13</th><th>ratio int-v3 probe</th><th>zip v13</th><th>zip int-v3</th><th>unzip v13</th><th>unzip int-v3</th>'
            f'<th>exact</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_gb(n):
    R = [(k, name, _j(B / "v16_gb" / f"{k}.json")) for k, name in SETS]
    R = [x for x in R if x[2]]
    if not R:
        return ""
    pc = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    line = lambda lab, f: f"<tr><td>{lab}</td>" + "".join(f"<td>{f(r)}</td>" for _, _, r in R) + "</tr>"  # noqa: E731
    sep = lambda lab: f"<tr class=sep><td colspan={len(R) + 1}>{lab}</td></tr>"  # noqa: E731
    body = "".join([
        line("bytes (GB)", lambda r: f"{r['bytes'] / 2**30:.2f}"),
        line("bytes per token", lambda r: f"{r['tokenize']['bytes_per_token']:.2f}"),
        line("tokenize MB/s (48 cores)", lambda r: f"{r['tokenize']['mb_s']:.0f}"),
        sep("active vocabulary (of 110,760 ids)"),
        line("distinct ids in the GB", lambda r: f"{r['vocab']['distinct']:,}"),
        line("ids covering 99.9% of tokens", lambda r: f"{r['vocab']['cover999']:,}"),
        line("distinct ids per 64 MB (median)", lambda r: f"{r['vocab']['per_64mb_median']:,}"),
        sep("per-GB token merges on freed ids: tokens saved"),
        *[line(f"{k:,} new ids", lambda r, k=k: pc(r["merges"]["rounds"][str(k)]["saved"])) for k in (1024, 4096, 16384, 32768)],
        sep("tokens whose 16 preceding tokens occurred before, followed by the same token"),
        line("earlier occurrence within 8K tokens", lambda r: pc(r["copy"]["16"]["within_8k"])),
        line("within 32K tokens", lambda r: pc(r["copy"]["16"]["within_32k"])),
        line("anywhere in the GB", lambda r: pc(r["copy"]["16"]["anywhere_gb"])),
        sep("other"),
        line("bytes in repeated lines (48+ B), same session", lambda r: pc(r["dedup"]["within_session"])),
        line("bytes in repeated lines, anywhere in the GB", lambda r: pc(r["dedup"]["anywhere_gb"])),
        line("tokens in hex / UUID / base64 / digit runs", lambda r: pc(r["spans"]["est_token_share"])),
    ])
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> What a header per 1 GB chunk could remove, measured on 1 GB samples (CPU, '
            'no model): sessions of two agent-trace sources and six system-log sources of the CLP benchmark (JSON lines), in file order '
            'and minified as the coder does, tokenized with the pruned tokenizer of v14. <i>Merges</i>: a post-pass on token ids that '
            'merges the most frequent adjacent pairs into new ids (rounds of the top 1K-16K pairs, greedy left to right, merged ids can '
            'merge again; exactly invertible, 8 bytes per new id in the header). <i>Copy</i>: an upper bound on the tokens an exact '
            'copy from earlier text could supply, by how far back the earlier occurrence is. Spans: share of tokens inside hex (16+), '
            'UUID, base64 (24+) or 6+ digit runs. data/benchmarks/gb_header_probe.py, jobs 2665884-2665886 (48 cores, 1-2 min '
            f'each).</caption><thead><tr><th></th>{"".join(f"<th>{name}</th>" for _, name, _ in R)}</tr></thead><tbody>{body}</tbody></table>')


def summary():
    r = _j(B / "v16_gb" / "clp_logs.json"), _j(B / "v16_gb" / "swe_smith.json")
    if not all(r):
        return ""
    return ("A CPU probe on 1 GB samples for the next design, a header per 1 GB chunk (<a href=\"#sec-10-5\">Sec. 10.5</a>), finds "
            f"that per-GB token merges cut the tokens to decode by {100 * r[1]['merges']['rounds']['4096']['saved']:.0f}% (agent traces) "
            f"to {100 * r[0]['merges']['rounds']['4096']['saved']:.0f}% (system logs) with 4,096 new ids, and that copies from anywhere "
            f"in the GB could supply {100 * r[1]['copy']['16']['anywhere_gb']:.0f}% of SWE-smith tokens against "
            f"{100 * r[1]['copy']['16']['within_32k']:.0f}% within a 32K segment. ")


def section(n0, plan_html=""):
    """HTML of Sec. 10.5; tables n0 .. n0 + 5."""
    tp, tg, t14, ten, tdm, tar = n0, n0 + 1, n0 + 2, n0 + 3, n0 + 4, n0 + 5
    return f"""<h3 id=sec-10-5>10.5 The v14 engine, and a plan for v16: a header per GB</h3>
<p><b>The int-v3 engine.</b> v14&rsquo;s integer format (int-v3) runs on a new CUDA engine (ilogs/engine/intv3.py): the LM head is
one int8 dot (1.15 ms per 2,048 rows against 4.0 ms for v13&rsquo;s int16 head), norms and attention outputs use static
power-of-two scales, and q is int8 per row so attention scores are one int8 dot. With the provisional (unhealed) model it zips
14-19% faster than v13 at the same coder settings, with exact round trips (<a href="#tab-{tp}">Table {tp}</a>); its ratio is
0.7-0.9% lower until the v14 heal (running) recovers it. The same engine runs the v15 draft of 4-bit global keys, matching its
test vector on short, long and 16,384-token rows. The Mac session decodes the probe&rsquo;s H100-made files bit for bit on the
MacBook GPU.</p>
{tab_probe(tp)}
<p><b>A header per GB (v16).</b> The user asked for much larger speed-ups on inputs of 1 GB and more: cut the input into 1 GB chunks,
each with a header that tells the decoder what is in the chunk (for example which tokens occur, with a tokenizer adapted to
them) and with invertible preprocessing that takes long or hard-to-code substrings out before the model runs. Unzip time is
the number of decode steps times the cost per step, so the header can help in three ways: fewer tokens (merges, side
streams), tokens decoded without a model step (copies), and cheaper steps (a smaller head over the active ids, shorter
attention once copies cover the long range). <a href="#tab-{tg}">Table {tg}</a> measures the room for each on 1 GB samples.</p>
{tab_gb(tg)}
{plan_html}
<p><b>ilogs-gpu-v14</b> (<a href="#tab-{t14}">Table {t14}</a>) is the healed int-v3 model on this engine: 0.20-0.50% better ratio
than v13, zip 12-16% faster and unzip 3-6% faster except enwik8 and code at 32K (+6.5%, +1%); its files decode bit for bit on the
MacBook (CPU, MPS and Metal). <b>ilogs-gpu-v14.1</b> restores the full vocabulary (151,669 ids) and adds permissively licensed
system logs to the heal: every evaluation set is better than v14, v12 and v11 in bits per byte (multilingual 8.7%), the four parts
here gain 0.02-0.15%, and zip and unzip take 0-3% longer for the larger head. Its files also decode bit for bit on the MacBook (50 of 50 files; the test
vector matches on CPU, MPS and Metal), where the larger head costs 2-4% per step.</p>
{tab_v14(t14)}
{ENGINE}
{ENGINE2.format(t=ten)}
{tab_engine(ten)}
{DEDUP.format(t=tdm)}
{tab_damage(tdm)}
{ARCHIVE.format(t=tar)}
{tab_archive(tar)}"""


PLAN = """<p><b>Plan.</b> Drafted with Fable in two rounds (design, then a revision on these numbers). Three findings set it. (1)
Copies are mostly long range on agent traces: SWE-smith goes from 27% of tokens copyable within a 32K segment to 60% across the
GB (22% of its bytes are lines repeated in other sessions: the same repositories and tool outputs). A short shared prompt cannot
hold that, but a dedup with a 1 GB window can, at no model cost. (2) Per-GB merges remove 45-76% of tokens at 4,096 new ids,
but merges and copies remove the same repeats, so the merge pass must be rerun on what is left after dedup. Also, new ids need
embeddings and head rows the model has never seen, so merges are used for speed only through a model trained once to step per
merged patch (a local decoder codes the base tokens inside a patch), not by retraining per GB. (3) The active vocabulary is
small on system logs (6.7K ids, a head 16x smaller) but about 70K ids on agent traces, so a subset head is a small gain there.
Tokenization at 12-21 MB/s on 48 cores is far faster than zip (0.3-0.5 MB/s per H100), so a per-GB pre-screen is cheap.</p>
<ul>
<li><b>v16a</b>: a 1 GB container with a header (stream directory, segment table, active-id bitmap of 14 KB); dedup of repeats
from anywhere in the GB as holes the LLM never decodes (today&rsquo;s dedup with a 1 GB window), tuning the minimum match;
LM head and CDF over the active ids. Expected 1.7x-2.6x fewer decoded tokens from dedup by the 32-token copy bound, measured end
to end before anything else.</li>
<li><b>v16b</b>: side streams for hex, UUIDs, base64, digit runs and timestamps (27% of system-log tokens, 7-9% of agent-trace
tokens), each value replaced by one placeholder token and coded by a deterministic CPU coder (deltas for timestamps and counters).</li>
<li><b>v16c</b>: near copies (inside a segment) prefilled in one multi-row pass instead of stepped, and a per-GB phrase dictionary
whose continuations are coded by a count model, if a teacher-forced pass shows the model spends little on their interior tokens.</li>
<li><b>v17</b>: a patch model on per-GB merges (trunk steps once per merged patch; trained once with random merge sets), if a short
float fine-tune keeps the ratio within 5%: 4-5x fewer trunk steps on agent traces, more on logs.</li>
</ul>"""


def _bench(dirname):
    import glob, re
    R = {}
    for f in glob.glob(str(B / dirname / "*.json")):
        r = json.load(open(f)); n = os.path.basename(f)
        R[(n.split("__")[0], int(re.search(r"seg(\d+)", n).group(1)), n.split("_min_")[1].split("__")[0])] = r
    return R


def _rat(r):
    return sum(f["bytes"] for f in r["files"].values()) / sum(f["zipped"] for f in r["files"].values())


def tab_v14(n):
    R = _bench("v14_full")
    R2 = _bench("v141_full")
    names = {"pairlogs": "PairLogsLong", "enwik8": "enwik8", "code": "code (4 MB)", "mongo": "MongoDB (4 MB)"}
    rows = ""
    for part in ("pairlogs", "enwik8", "code", "mongo"):
        for seg in (8192, 32768):
            a, b = R.get((part, seg, "v13")), R.get((part, seg, "v14"))
            if not (a and b):
                continue
            ab, bb = a["batch"], b["batch"]
            c, c0 = R2.get((part, seg, "v141")), R2.get((part, seg, "v14"))
            if not c0:
                c = None
            cb = c["batch"] if c else None; c0b = c0["batch"] if c else None
            ok = "yes" if ab["roundtrip"] and bb["roundtrip"] and (cb is None or cb["roundtrip"]) else "<b>no</b>"
            v141 = (f"<td>{_rat(c):.2f} {_dd(_rat(c), _rat(c0), '{:+.2f}%')}</td><td>{cb['zip_s']:.1f} {_dd(cb['zip_s'], c0b['zip_s'], higher=False)}</td>"
                    f"<td>{cb['unzip_s']:.1f} {_dd(cb['unzip_s'], c0b['unzip_s'], higher=False)}</td>") if c else "<td></td><td></td><td></td>"
            rows += (f"<tr><td>{names[part]}</td><td>{seg:,}</td><td>{_rat(a):.2f}</td><td>{_rat(b):.2f} {_dd(_rat(b), _rat(a), '{:+.2f}%')}</td>"
                     f"<td>{ab['zip_s']:.1f}</td><td>{bb['zip_s']:.1f} {_dd(bb['zip_s'], ab['zip_s'], higher=False)}</td>"
                     f"<td>{ab['unzip_s']:.1f}</td><td>{bb['unzip_s']:.1f} {_dd(bb['unzip_s'], ab['unzip_s'], higher=False)}</td>{v141}<td>{ok}</td></tr>")
    if not rows:
        return ""
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> ilogs-gpu-v14 against v13 on one H100 in the same job (1 MB benchmark parts; '
            'code and MongoDB 4 MB per input; minified; ratio = input / output bytes; zip and unzip seconds, model load excluded, one '
            'run; parentheses: change against v13, blue = better). Both run the engine with this section&rsquo;s slot and memory fixes. '
            'v14 = the healed int-v3 model (pruned vocabulary, int8 head, static int8 attention-output inputs, int8 q) with v13&rsquo;s '
            'coder settings. v14.1 columns: v14.1 (full vocabulary, syslog heal) against v14, both re-run in later jobs on the engine of '
            'commit 137c9db; v14.1 parentheses compare with that v14 run, whose times are not shown. slurm_scripts/v14bench.sh '
            '(jobs 2666156-2666159) and v141bench.sh (jobs 2666618-2666621).</caption><thead><tr><th>part</th><th>segment</th>'
            '<th>ratio v13</th><th>ratio v14</th><th>zip v13</th><th>zip v14</th><th>unzip v13</th><th>unzip v14</th><th>ratio v14.1</th><th>zip v14.1</th><th>unzip v14.1</th><th>exact</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_damage(n):
    R = [(k, name, _j(B / "v16_gb" / f"damage_{k}_gb.json")) for k, name in SETS[:2]]
    R = [x for x in R if x[2]]
    if not R:
        return ""
    lab = [("orig", "no dedup"), ("doc", "dedup per document (today, 32 tokens)"), ("gb16", "GB dedup, copies of 16+ tokens"),
           ("gb32", "GB dedup, 32+"), ("gb64", "GB dedup, 64+"), ("gb32_t32", "32+, last 32 copied tokens coded again"),
           ("gb32_ctx32", "32+, last 32 copied tokens as uncoded context"), ("gb16_ctx32", "16+, last 32 as uncoded context"),
           ("gb32_nl", "32+, copies cut to line boundaries")]
    body = ""
    for key, text in lab:
        cells = ""
        for _, _, r in R:
            v, o = r["variants"].get(key), r["variants"]["orig"]
            if not v:
                cells += "<td></td><td></td><td></td>"; continue
            first = v["by_distance"].get("1-1", {}).get("extra_per_token", 0)
            cells += (f"<td>{v['ratio']:.1f} {_dd(v['ratio'], o['ratio']) if key != 'orig' else ''}</td><td>{100 * v['residual']:.0f}%</td>"
                      f"<td>{first:+.1f}</td>")
        body += f"<tr{' class=ref' if key == 'orig' else ''}><td>{text}</td>{cells}</tr>"
    head = "".join(f"<th colspan=3>{name}</th>" for _, name, _ in R)
    sub = "".join("<th>ratio</th><th>tokens left</th><th>bits, 1st token after a hole</th>" for _ in R)
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> Does removing repeats before the LLM make the rest harder to predict? Each 1 GB '
            'chunk is parsed with the dedup parser (copies may come from anywhere earlier in the GB); its last 64 MB is scored with v13&rsquo;s '
            'integer model at 32,768-token segments (one zip-speed pass per variant; bits = 30 - log2 of each token&rsquo;s CDF interval). '
            'Ratio counts the LLM bits plus the copy list (LZMA columns); parentheses: change against no dedup. "bits, 1st token after a hole": '
            'extra bits on the first kept token after a removed span, against the same token without dedup (the extra beyond the 4th token is '
            'under 0.6 bits and beyond the 16th about 0). Uncoded context: the decoder would prefill those tokens without coding them, which '
            'needs the copy&rsquo;s source decoded first (an upper bound). Neither set is in the fine-tuning mix. data/benchmarks/dedup_damage.py, jobs 2665965-2665966.</caption>'
            f'<thead><tr><th rowspan=2>variant</th>{head}</tr><tr>{sub}</tr></thead><tbody>{body}</tbody></table>')


ENGINE = """<p><b>Engine fixes (with Fable&rsquo;s engine review).</b> An unzip profile of the int-v3 engine shows the GPU busy 95-97% of
the time, with integer attention at 60-65% of kernel time, int8 GEMMs at 14-15% and the head and CDF at 4-6%. The attention kernel
already moves K and V at about 2 TB/s, about 3 TB/s with its score scratch, so the remaining gains come from moving fewer bytes or
from more rows per step. Three bugs showed only once every slot was busy, on 16 MB inputs: the slot count assumed 2-byte bf16 K/V
for the int8 cache (half the slots), the logits buffer was cached once per row count (a GB leak: even v13 ran out of memory zipping
16 MB), and each captured step graph kept its own attention scratch. With int8 slot sizing (175 instead of 87 slots at 32K), one
logits buffer, one scratch and one graph pool, unzip of 16 MB of agent traces takes 6-14% less time with the same bytes.</p>
<details class="more fail"><summary>Unsuccessful: skipping V for key blocks whose integer P is 0 (exact, but unzip +22%)</summary>
<p>On real text 43-74% of the global layers&rsquo; 64-key blocks carry a nonzero integer weight at 32K context (78-93% at 8K), so
pass 2 could skip the V of the rest. Loading V with a mask that is false for such blocks gives the same integers but made unzip of
16 MB 22% slower (SWE-smith 206 to 252 s, AgentTrove 137 to 169 s): the mask depends on the same iteration&rsquo;s P, which stops the
load from being issued ahead, as the earlier branch version did. A list of live blocks built after pass 1 (as paged attention&rsquo;s
block tables) would avoid that.</p></details>"""


DEDUP = """<p><b>Dedup across the GB.</b> The user asked whether removing repeats makes the rest harder to predict. It does, at the
splice: the first token after a removed span costs 10-12 more bits, the next three 1.4-1.8 bits each, and the damage is gone after
about 16 tokens. So a hole costs about 16 bits plus about 20 bits in the copy list, and only copies on which the LLM spends more
than that pay. Copies of 64+ tokens do: they raise the ratio by 73% on SWE-smith and 26% on AgentTrove while leaving 44-57% of the
tokens for the LLM (<a href="#tab-{t}">Table {t}</a>). Letting the decoder see the last 32 copied tokens as uncoded context removes
the splice damage completely; cutting copies at line boundaries does too, but JSON traces have few real newlines, so it keeps few
copies. Next: copies of 64+ tokens over the GB first (no model change), then uncoded context for shorter copies.</p>"""


# v17 engine screens (data/benchmarks/results/v17_engine/ab.jsonl): (tag, reference tags, part, what, kept)
SCREENS = [
    ("all", ["base"], "AgentTrove", 32768, "int8 KV slot sizing (175 slots, was 87), logits buffer slices, shared scratch and graph pool", True),
    ("all", ["base"], "SWE-smith", 32768, "the same", True),
    ("splitT9999", ["base1", "base2"], "AgentTrove", 32768, "split-K for long global decode at any tile count (was up to 48 tiles)", True),
    ("splitT256b", ["base1", "base2"], "AgentTrove", 32768, "the same, threshold 256 (repeat)", True),
    ("splitT9999_swe", ["base_swe"], "SWE-smith", 32768, "the same", True),
    ("splitT9999_8k", ["base8k"], "AgentTrove", 8192, "the same", True),
    ("main17", ["base1", "base2"], "AgentTrove", 32768, "both kept changes of this round together (main, commit d70991e): split-K and the copy-list LZMA fix", True),
    ("main17_swe", ["base_swe"], "SWE-smith", 32768, "the same", True),
    ("main17_8k", ["base8k"], "AgentTrove", 8192, "the same", True),
    ("pipe1", ["pipe0"], "AgentTrove", 32768, "zip in 16 MB groups, tokenizing the next group on a thread while the GPU zips (64 MB input, same job)", True),
    ("skip2", ["skip0"], "AgentTrove", 32768, "skip V of all-zero-P key blocks with a masked load", False),
    ("skip3", ["base1", "base2"], "AgentTrove", 32768, "list of live key blocks built between the passes; pass 2 walks it", False),
    ("skip3_8k", ["base8k"], "AgentTrove", 8192, "the same", False),
    ("s16r", ["main17"], "AgentTrove", 32768, "int16 score scratch (z = running max - score) for rows with esh &le; 5", False),
    ("s16r_8k", ["main17_8k"], "AgentTrove", 8192, "the same", False),
    ("wrecomp", ["base1", "base2"], "AgentTrove", 32768, "windowed layers recompute scores in pass 2 (no scratch)", False),
    ("wrecomp8k", ["base8k"], "AgentTrove", 8192, "the same", False),
    ("lag1", ["base1", "base2"], "AgentTrove", 32768, "host reads the previous chunk's done flags while the next chunk runs", False),
    ("lag1_8k", ["base8k"], "AgentTrove", 8192, "the same", False),
    ("spec2", ["base1", "base2"], "AgentTrove", 32768, "at most 2 drafts per step (v13: 3, adaptive)", False),
    ("spec5", ["base1", "base2"], "AgentTrove", 32768, "at most 5 drafts per step", False),
    ("astages4", ["base1", "base2"], "AgentTrove", 32768, "4 software pipeline stages in decode attention (was 3)", False),
    ("qzip32", ["base1", "base2"], "AgentTrove", 32768, "zip attention tiles of 32 queries (was 16)", False),
]


def tab_engine(n):
    rows = [json.loads(l) for l in open(B / "v17_engine" / "ab.jsonl")] if (B / "v17_engine" / "ab.jsonl").exists() else []
    if not rows:
        return ""
    by = {}
    for r in rows:
        by.setdefault((r["tag"], r["part"].split(":")[1] if r["part"].startswith("gb:") else r["part"]), r)
    setkey = {"AgentTrove": "agenttrove", "SWE-smith": "swe_smith"}  # pipe rows: 64 MB part (gb:agenttrove:64)
    body, prev_kept = "", True
    for tag, refs, sname, seg, what, kept in SCREENS:
        k = setkey[sname]
        r = by.get((tag, k)); rf = [by.get((t, k)) for t in refs]
        if r is None or None in rf:
            continue
        z0 = sum(x["zip_s"] for x in rf) / len(rf); u0 = sum(x["unzip_s"] for x in rf) / len(rf)
        ok = "yes" if r["roundtrip"] and all(r["sha"] == x["sha"] for x in rf) else "<b>no</b>"
        if prev_kept and not kept:
            body += '<tr class=sep><td colspan=7>tried and dropped</td></tr>'
        prev_kept = kept
        body += (f"<tr><td>{what}</td><td>{sname}</td><td>{seg:,}</td><td>{r['zip_s']:.1f} {_dd(r['zip_s'], z0, higher=False)}</td>"
                 f"<td>{r['unzip_s']:.1f} {_dd(r['unzip_s'], u0, higher=False)}</td><td>{u0:.1f}</td><td>{ok}</td></tr>")
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> Engine changes, each run as its own one-GPU job on one H100 from a frozen copy '
            'of the code (slurm_scripts/v17_ab.sh): zip and unzip seconds for the first 16 MB of sessions of a 1 GB probe set '
            '(model load excluded, one run), int-v3 probe model with v13&rsquo;s coder settings. Parentheses: change against the reference '
            'run of the same set and segment (the mean of two baseline jobs where there are two; they differed by 0.5%, the noise between '
            'nodes); blue = faster. Same bytes: the container hash equals the reference&rsquo;s and the round trip is exact. '
            'data/benchmarks/engine_ab_env.py, results in data/benchmarks/results/v17_engine/ab.jsonl.</caption>'
            '<thead><tr><th>change</th><th>set</th><th>segment</th><th>zip s</th><th>unzip s</th><th>reference unzip s</th><th>same bytes</th></tr></thead>'
            f'<tbody>{body}</tbody></table>')


ENGINE2 = """<p><b>Engine round 2 (overlap of computation and memory traffic, with Fable).</b> Each idea ran as its own one-GPU job, many at
once (<a href="#tab-{t}">Table {t}</a>). Two changes are kept, both with the same bytes. (1) The copy list of each input was compressed
with LZMA2 at preset 9, whose 64 MiB dictionary is set up on every call (28 ms, three calls per input): on AgentTrove, whose sessions
are short, that was 40% of zip time (90 of 227 s for 64 MB). A dictionary just larger than the input gives the same bytes; zip of
16 MB takes 42% less time on AgentTrove and 15% less on SWE-smith, and the GPU now does 90-93% of zip. (2) Splitting the keys of long
global layers over several programs (split-K) for every tile instead of up to 48 tiles keeps more memory requests in flight: unzip at
32K takes 4-7% less time, unchanged at 8K. (3) Zip now tokenizes the next 32 MB group on a thread while the GPU zips the current
one (2% less zip time on 64 MB; it hides the tokenizer's 5-7% but smaller GPU batches give part of it back). Everything that tried to save attention traffic by skipping or shrinking the score scratch
was exact but slower (live-block list +4%, int16 scratch +9 to +14%, windowed recompute +6 to +10%): the scratch of one program is
written and read back within microseconds and most likely served from the 50 MB L2, so the HBM cost is K and V, which only a new format
(4-bit keys and values, v15) can cut. The host is not the gap either: reading the done flags one chunk late made unzip 2-3% slower, and
the MacBook session measured host time at under 2% of a step.</p>"""


ARCHIVE = """<p><b>ilogs-gpu-v15: one archive per chunk.</b> v15 keeps v14.1&rsquo;s model and coder and puts the inputs of a chunk (up to
1 GB) into one archive (ilogs/archive/gb.py): one dedup parse over the chunk&rsquo;s whole token stream finds copies of 64 or more
tokens from anywhere earlier in the chunk (192 or more within 32K tokens, where the model predicts repeats well), the rest of each
input is coded as in v14.1 without its own dedup, and the decoder expands the copies after all inputs are decoded, so no input waits
on another. The header holds the copy list (LZMA columns, about 4% of the output). On 64 MB it improves the ratio by 10% on
AgentTrove and 23% on SWE-smith, and both zip and unzip get faster because the LLM codes 1.5-2x fewer tokens (<a href="#tab-{t}">Table {t}</a>).
<b>ilogs-gpu-v15.1</b> adds an exact active-vocabulary mask to the header: a bitmap of the ids that occur in the chunk&rsquo;s
residual, and the integer head gives every other id the lowest logit, so its CDF weight is the 2-unit floor and the decoder computes
the same integers. On the CLP logs (4,443 ids, 3% of the vocabulary; 3.3 KB bitmap) it adds 1.7% at the same speed. Agent traces
use 22-26% of the ids, and there the 10-12 KB bitmap costs about as much as it saves (AgentTrove +0.05%, SWE-smith -0.37%), so v15.1
writes the mask only for chunks of 4M or more tokens that use at most 10% of the ids. That rule was a guess from 64 MB runs, where
the bitmap is large next to the output. Same-job runs with and without the mask (v15.3, 64 MB) show the coded stream gains on every
set even at 41% of ids present: held-out agent +0.93%, held-out syslog +0.89%, AgentTrove +0.58%, SWE-smith +0.54%, PairLogs +0.25%,
before the bitmap (5-15 KB, net -0.58% to +0.51% at 64 MB, about 0.05% at 1 GB), at the same unzip time. So v15.4 writes the mask
for any chunk of 1.75M or more tokens using at most 75% of the ids. Two other changes were measured and not kept.
Choosing copies by the coder&rsquo;s own bits (a first zip pass without dedup; copies of 64+ tokens always kept, shorter ones kept
when the model spends over 52 bits on them) gains 2.7% on AgentTrove but loses 1.4% on SWE-smith and makes zip 2.4 times slower.
A 256 MB chunk of AgentTrove reaches 26.10 against 26.03 for 64 MB, so most of the gain is already there at 64 MB.
On system logs, copies buy speed, not ratio. The model codes a repeated log line in almost no bits, while each copy costs 36-52 bits
in the copy list, so longer minimum copies raise the CLP ratio from 43.01 (64/192) to 54.06 (96/192), 57.07 (128/256) and 58.10
(192/384), and keeping only copies the model would spend more than 200 bits on reaches 61.47 (+43%) with 99% of the tokens left
to the model; unzip then takes 42-54% longer, since fewer tokens are skipped. On agent traces the same changes move the ratio by
under 1%. The copy setting is therefore a choice between ratio and unzip time on log-like data; v15 keeps 64/192.
<b>ilogs-gpu-v15.2</b> teaches the model where the holes are. A copy removes text the model would have used as context, so the
first tokens after a hole cost extra bits. The fine-tuning session trained v14.1 for 500 more steps on text with holes cut by the
same parse and a marker token (id 151669, an embedding row with no tokenizer entry) before the first token after each hole; the
archive then feeds that marker as an uncoded input position at every hole (both sides know the holes from the copy list, so it costs
no bits). In the same job, the marker raises the CLP ratio from 43.01 to 46.24 (+7.5%) and AgentTrove from 26.03 to 26.25 (+0.8%),
at the same speed and with exact round trips; the trained model without the marker gains only 0.1-0.7%. AgentTrove is not in the
fine-tuning mix; three of the six CLP sources are (cockroachdb, elasticsearch, spark). On held-out sets that share no 32-token
window with any training source (19 MB of agent traces from 8 sources, 32 MB of system logs from 7), the GB archive gains 10.2%
(agent) and 7.0% (logs) over per-input containers and the marker adds 0.2% and 1.4%, so v15.2 is 10.4% and 8.6% above v14.1
(8.6% also without the three log sources that share templates with training data); the CLP gain was inflated by its trained
sources and dense holes. On plain held-out text (no holes) the probe&rsquo;s bits per
byte equal those of a control trained the same number of steps without holes. <b>ilogs-gpu-v15.3</b> replaces the 500-step probe with a 5,000-step heal on
the same recipe and a trained marker row: its plain held-out bits per byte are 0.06-0.24% below v14.1 on every set, so short inputs
coded without an archive gain too, and with the marker it reaches 27.52 on the held-out agent traces and 23.26 on the held-out logs
(v15.2: 27.48 and 23.25), exact and at the same speed. <b>ilogs-gpu-v15-l14</b> is a faster second line: the fine-tuning session cut v14.1 to
14 of its 20 layers (all four global-attention layers kept), healed it for 15,000 steps and then 2,500 with holes and the marker. On
the held-out sets its archive unzips 14% (agent) and 12% (logs) faster than v15&rsquo;s and costs 7.3% and 1.9% of v15.3&rsquo;s
ratio; against v14.1 per input it is better on both counts (ratio +2.5% and +6.6%, unzip 19% and 16% faster). It suits log data
best; v15.3 stays the default.</p>"""


def tab_archive(n):
    p = B / "v15_gb" / "bench.jsonl"
    if not p.exists():
        return ""
    rows = {}
    for line in open(p):
        r = json.loads(line)
        rows[(r["set"], round(r["bytes"] / (1 << 20)), r["arm"])] = r  # latest run of each arm; MB coded (a set of one file gives all of it)
    names = dict(SETS)
    body, gm = "", []
    order = {k: i for i, (k, _) in enumerate(SETS[3:] + SETS[:3])}  # held-out sets first
    for (gs, mb, arm), r in sorted(rows.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][1], kv[0][2] != "per-input", kv[0][2])):
        base = rows.get((gs, mb, "per-input"))
        if arm == "per-input":
            body += (f"<tr class=ref><td>{names.get(gs, gs)}</td><td>{mb:g}</td><td>{r['inputs']:,}</td><td>per input (v14.1)</td>"
                     f"<td>{r['ratio']:.2f}</td><td>{r['zip_s']:.0f}</td><td>{r['unzip_s']:.0f}</td><td></td><td></td><td>{'yes' if r['roundtrip'] else 'NO'}</td></tr>")
            continue
        st = r.get("stats", {})
        same = base is not None and base.get("job") == r.get("job")
        dz = f" {_dd(r['zip_s'], base['zip_s'], higher=False)}" if same else ""
        du = f" {_dd(r['unzip_s'], base['unzip_s'], higher=False)}" if same else ""
        res = f"{100 * st['residual'] / st['tokens']:.0f}%" if st.get("tokens") else ""
        arm0, _, tag = arm.partition(" [")
        q = arm0[2:].split("/")
        if len(q) < 2 or gs not in names:  # later runs (other arm names, rate sets): Table 1b lists every run
            continue
        lab = f"GB archive {q[0]}/{q[1]}"
        for t in q[2:]:
            lab += {"bits": f", short ones kept if over {t[4:]} bits", "keep": f" (all of {t[4:]}+ kept)",
                    "nomask": ", no vocab mask", "marker": ", splice marker", "nogains": ", no gains", "gains": ", gains",
                    "oos": " (held-out half)"}.get(t.rstrip("0123456789"), f", {t}")
        if tag:
            lab += {"spliceB]": " [B]", "heal2500]": " [H]", "v15b]": " [v15.3]", "l14s]": " [14L]"}.get(tag, f"; model {tag[:-1]}")
        if base:
            gm.append(r["ratio"] / base["ratio"])
        body += (f"<tr><td>{names.get(gs, gs)}</td><td>{mb:g}</td><td>{r['inputs']:,}</td><td style='min-width:260px'>{lab}</td>"
                 f"<td>{r['ratio']:.2f} {_dd(r['ratio'], base['ratio']) if base else ''}</td><td>{r['zip_s']:.0f}{dz}</td>"
                 f"<td>{r['unzip_s']:.0f}{du}</td><td>{res}</td><td>{st.get('copies', 0):,}</td><td>{'yes' if r['roundtrip'] else 'NO'}</td></tr>")
    return (f'<div style="max-height:640px;overflow:auto"><table id=tab-{n}><caption><b>Table {n}.</b> ilogs-gpu-v15&rsquo;s GB archive against v14.1&rsquo;s per-input containers on the '
            'first MB megabytes of sessions of each 1 GB probe set (CLP is one 64 MB file), one H100 per job. Ratio = input bytes / output bytes; zip and unzip in '
            'seconds, model load excluded, one run each. Parentheses: change against the shaded per-input row of the same set and size '
            '(blue = better); time changes are shown only when both ran in the same job. "copies m/n": minimum copy length from anywhere '
            'in the chunk / within 32K tokens; "tokens left": share of the chunk&rsquo;s tokens the LLM still codes. data/benchmarks/'
            'gb_archive_bench.py, results/v15_gb/bench.jsonl. Held-out sets (first): no 32-token window in common with any training source '
            '(data/benchmarks/results/heldout_engine.json); scroll for the probe sets. Model of the row: v14.1 unless marked [B] (the splice-B '
            'probe, v14.1 + 500 steps trained with holes; v15.2&rsquo;s model) [H] (the K4 + splice heal at step 2,500, run with K4 off) [v15.3] (v14.1 + 5,000 steps with holes and a trained marker) or [14L] (14 of the 20 layers, healed 15,000 steps, then 2,500 with holes).</caption><thead style="position:sticky;top:0;background:#fff;z-index:1"><tr><th>set</th><th>MB</th><th>inputs</th><th>container</th>'
            '<th>ratio</th><th>zip s</th><th>unzip s</th><th>tokens left</th><th>copies</th><th>exact</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')
