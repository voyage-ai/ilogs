"""GB archive (ilogs/archive/gb.py) against per-input containers, same job: the first MB megabytes of sessions of a 1 GB probe set
(data/benchmarks/gb_header_probe.py) zipped and unzipped by ilogs-gpu-v14.1's coder, once as per-input containers (dedup
inside each input, today) and once as one archive with copies over the whole chunk (m_far / m_near from argv). Ratio = input
bytes / output bytes; zip and unzip seconds (model load excluded, one run); round trip. Appends one JSON line per arm to
data/benchmarks/results/v15_gb/bench.jsonl. Run: .venv/bin/python data/benchmarks/gb_archive_bench.py SET MB [m_far/m_near[/bits] ...] [--no-base]"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

MARKER = 151669  # splice marker id (ilogs/finetune SPLICE=B): the first embedding row with no tokenizer entry
args = [a for a in sys.argv[1:] if not a.startswith("--")]
gset, mb = args[0], float(args[1])
def _arm(a):  # m_far/m_near[/N or bN: select by bits][/kL: always keep copies of L+][/m0: no vocabulary mask][/mk: splice marker][/gN: v16 gains on N MB]
    q = a.split("/"); thr, mask, kl, mk, g = None, True, None, None, None
    for t in q[2:]:
        if t == "m0":
            mask = False
        elif t == "mk":
            mk = MARKER
        elif t.startswith("k"):
            kl = int(t[1:])
        elif t.startswith("g"):
            g = int(t[1:])
        else:
            thr = int(t.lstrip("b"))
    return int(q[0]), int(q[1]), thr, mask, kl, mk, g


if any("/" in a for a in args[2:]):
    arms = [_arm(a) for a in args[2:]]
else:  # older form: m_far m_near pairs
    arms = [(int(args[k]), int(args[k + 1]), None, True, None, None, None) for k in range(2, len(args), 2)]
arms = arms or [(64, 192, None, True, None, None, None)]
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v14.1")
V = versions.VERSIONS[VER]
VM = {k: v for k, v in V.get("archive", {}).items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "fmt", "vfull_max_tokens", "compact_max_bytes", "size_tiers", "nmix", "nmix_probe", "nmix_skip_seg")}  # the version's mask rule (fmt, vfull_max_tokens: small-archive cuts, ilogs/archive/compact.py)
if os.environ.get("GB_FMT0") == "1":  # per-GB curve: the 1 GB archive is above compact_max_bytes, so score small sets in the v2 layout too
    VM.pop("fmt", None); VM.pop("compact_max_bytes", None); VM.pop("size_tiers", None)
if os.environ.get("GB_PAIRS"):  # token pairs (ilogs/archive/pairs.py): GB_PAIRS="dict=archive|model|<pairs.npy>,n=4096,seg=tokens|events,rule=a|mean|file"
    VM["pairs"] = dict(x.split("=", 1) for x in os.environ["GB_PAIRS"].replace(";", ",").split(",") if x)  # ";" also separates (ab.py arms)
if os.environ.get("GB_VPACK"):  # v17.5 probe: packed vocabulary on any version
    VM["vpack"] = os.environ["GB_VPACK"] == "1"
if os.environ.get("GB_FIELDS"):  # typed-field side streams (ilogs/archive/fields.py): GB_FIELDS="ts+hex+id" or "auto"
    VM["fields"] = tuple(os.environ["GB_FIELDS"].split("+"))
if os.environ.get("GB_NMIX"):  # ngram-mix table id (ilogs/engine/ngram_mix.py; 0 = $ILOGS_NMIX_TABLE), "-1": off under a version that has it
    VM["nmix"] = None if os.environ["GB_NMIX"] == "-1" else int(os.environ["GB_NMIX"])
VGAINS = V.get("archive", {}).get("gains")  # v16: the version's per-archive gains (an arm's /gN overrides the sample size)
# GB_MODEL / GB_INT: another merged checkpoint and int file with the version's coder (the splice-trained probes)
_t0 = time.time()
c = EngineCoder(os.environ.get("GB_MODEL", V["model"]), **dict(V["coder"], **({"int_model": os.environ["GB_INT"]} if os.environ.get("GB_INT") else {}),
                                                              **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {}),
                                                              **({"kv_gb": float(os.environ["GB_KVGB"])} if os.environ.get("GB_KVGB") else {}),
                                                              **({"spec": int(os.environ["GB_SPEC"])} if os.environ.get("GB_SPEC") else {}),
                                                              **({"draft_head": os.environ["GB_DHEAD"]} if os.environ.get("GB_DHEAD") else {}),
                                                              # GB_K4="3,10": K4 keys on these stored layers (v17.5; windowed or not)
                                                              **({"k4": [int(i) for i in os.environ["GB_K4"].split(",") if i]} if os.environ.get("GB_K4") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
XTUNE = None
if os.environ.get("GB_GSPLIT") == "1":  # v16 out-of-sample: gains tuned on the first half of the files, every arm on the second half
    XTUNE, x = x[0::2], x[1::2]  # alternate files: tune and test halves share sources, as a sample spread over one chunk
nb = sum(len(t.encode()) for t in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
LOAD_S = time.time() - _t0  # model load + int file + first graphs: paid once per process, i.e. once per GB archive
# GB_FIT=1: also time every arm on the first quarter of the inputs (by bytes) in the same job, so a per-GB estimate can split
# the time into a fixed cost per archive (graph capture, decode tail) and a cost per byte: T(B) = a + b B
FIT = os.environ.get("GB_FIT") == "1"
_cum, xq = 0, []
for t_ in x:
    if _cum >= nb / 4:
        break
    xq.append(t_); _cum += len(t_.encode())
nbq = sum(len(t_.encode()) for t_ in xq)
out = ROOT / "data/benchmarks/results/v15_gb"; out.mkdir(parents=True, exist_ok=True)


def emit(r):
    r.update(set=gset, mb=mb, version=VER, bytes=nb, inputs=len(x), load_s=round(LOAD_S, 2), slots=c.slots, kv_gb=os.environ.get("GB_KVGB"), job=os.environ.get("SLURM_JOB_ID"), segment=c.segment if hasattr(c, "segment") else None)
    if os.environ.get("GB_TAG"):  # another model (GB_MODEL / GB_INT): its arms are named "<arm> [<tag>]"
        r["arm"] = f"{r['arm']} [{os.environ['GB_TAG']}]"; r["model"] = os.environ.get("GB_MODEL")
    print(json.dumps(r), flush=True)
    open(out / "bench.jsonl", "a").write(json.dumps(r) + "\n")


def quarter(zf, uf):
    """The same arm on the first quarter of the inputs: {bytes, inputs, zip_s, unzip_s, out_bytes, roundtrip}."""
    torch.cuda.synchronize(); t = time.time(); o = zf(xq); torch.cuda.synchronize(); z = time.time() - t
    t = time.time(); y = uf(o); torch.cuda.synchronize(); u = time.time() - t
    n = sum(map(len, o)) if isinstance(o, list) else len(o)
    return dict(bytes=nbq, inputs=len(xq), zip_s=round(z, 2), unzip_s=round(u, 2), out_bytes=n, roundtrip=y == xq)


if "--no-base" not in sys.argv:
    torch.cuda.synchronize(); t = time.time(); b = c.compress_many(x); torch.cuda.synchronize(); z = time.time() - t
    t = time.time(); y = c.decompress_many(b); torch.cuda.synchronize(); u = time.time() - t
    r = dict(arm="per-input", ratio=nb / sum(map(len, b)), zip_s=z, unzip_s=u, roundtrip=y == x, out_bytes=sum(map(len, b)))
    if FIT:
        r["quarter"] = quarter(c.compress_many, c.decompress_many)
    emit(r)
for mf, mn, thr, mask, kl, mk, g in arms:
    if os.environ.get("GB_COPY"):  # copy thresholds per arm env (ab.py arms): GB_COPY="48/128"
        mf, mn = map(int, os.environ["GB_COPY"].split("/"))
    if g == 0:  # /g0: no gains even under a version that has them (the same-job reference)
        GA = {}
    elif g:  # /gN: gains on an N MB sample (the version's other gain settings, e.g. lr, kept)
        GA = dict(gains=dict(VGAINS or {}, sample_bytes=g * 1_000_000, epochs=int(os.environ.get("GB_GEPOCHS", (VGAINS or {}).get("epochs", 1))), sample_texts=XTUNE))
    else:
        GA = dict(gains=dict(VGAINS, sample_texts=XTUNE)) if VGAINS and mask else {}  # /m0 arms: neither mask nor gains
    if os.environ.get("GB_SCALES") and g != 0:  # channel scales (research/compress/ilogs_research/archive_scales.py; with the arm's gains if any): GB_SCALES=<lr>, e.g. 4e-3
        GA = dict(GA, scales=dict(lr=float(os.environ["GB_SCALES"]), sample_bytes=16_000_000, sample_texts=XTUNE))
    torch.cuda.synchronize(); t = time.time(); a = gb_archive.compress_archive(c, x, mf, mn, thr, vmask=mask, keep_len=kl, marker=mk, **VM, **GA); torch.cuda.synchronize(); z = time.time() - t
    st = dict(c.archive_stats)
    nprobe = c.stats.get("nmix_probe") if VM.get("nmix_probe") else None  # v20.3 mixture switch: probe decision
    t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
    ust = {k: c.stats.get(k) for k in ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "accepted_per_step", "steady_s",
                                       "steady_tokens", "tokens_total", "capture_s", "cap_slots", "n_jobs", "ngram_index", "slot_steps", "gate_agr", "nmix")}  # unzip side
    if st.get("events"):  # token pairs: the coder's counts are events; steady rate in original residual tokens (archive-wide tokens per event)
        ust["tokens_per_event"] = round(st["residual"] / st["events"], 5)
    emit(dict(arm=f"gb{mf}/{mn}" + (f"/bits{thr}" if thr is not None else "") + (f"/keep{kl}" if kl else "") + ("/marker" if mk is not None else "") + ("" if mask else "/nomask") + ("/sc" if GA.get("scales") else "") + (f"/gains{g}" + ("/oos" if XTUNE else "") if g else "/nogains" if g == 0 else "/gains" if GA else ""), ratio=nb / len(a), zip_s=z, unzip_s=u, roundtrip=y == x, out_bytes=len(a),
              sha=hashlib.sha256(a).hexdigest()[:16], **({"nmix_probe": nprobe} if nprobe else {}), unzip_stats=ust, gains_info=st.get("gains_info"), scale_flags=st.get("scale_flags"), stats={k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items() if not isinstance(v, (dict, list))},
              per_input=dict(body=st.get("body_bytes"), inp=st.get("in_bytes")) if st.get("body_bytes") else None,
              # GB_RSHA=1: sha256 of all input bytes and of all restored bytes (concatenated in input order), for real-GB checks
              **({"in_sha256": hashlib.sha256("".join(x).encode()).hexdigest(), "restored_sha256": hashlib.sha256("".join(y).encode()).hexdigest()}
                 if os.environ.get("GB_RSHA") == "1" else {}),
              **({"quarter": quarter(lambda xs: gb_archive.compress_archive(c, xs, mf, mn, thr, vmask=mask, keep_len=kl, marker=mk, **VM, **GA),
                                     lambda a_: gb_archive.decompress_archive(c, a_))} if FIT else {})))
