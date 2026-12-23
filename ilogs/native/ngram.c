/* N-gram dictionary lookup for ilogs.classify: tokenize, hash, look up scores, sum (no model, no float library, no threads of
its own; every scan releases the GIL, so Python threads run it in parallel).

  tokens   runs of word characters, or single characters that are neither word nor space (classes: ngram_classes.h)
  keys     FNV-1a over a token's code points; a 64-bit mix gives the key of the token and of the pair with the next token.
           Dictionaries keep the low 48 bits, so files hold no text.
  table    open addressing; a slot is a uint32 tag (bits 16..47 of the key, 0 = empty) and C int16 scores
  score    per window of W whitespace-separated words, at most 8 W tokens (W = 0: the whole text), and output o:
             const[o] + I[o] / sqrt(A) + M[o] / n
           (with `once`, each distinct n-gram of the window counts once)
           I = sum of the idf-weighted scores, A = sum of the idf weights, M = sum of the plain scores, n = n-grams found.
           With one output the text's score is its highest window. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ngram_classes.h"

#if defined(__GNUC__) || defined(__clang__)
#define PREFETCH(p) __builtin_prefetch(p)
#else
#define PREFETCH(p) ((void)0)
#endif

enum { WORD = 1, SPACE = 2, OTHER = 3, AHEAD = 24, MAXC = 512 };
#define FNV0 0xCBF29CE484222325ULL
#define FNVP 0x100000001B3ULL
#define KEY48 0xFFFFFFFFFFFFULL

static uint8_t *CLS; /* class of every code point */

static inline uint64_t mix(uint64_t h) {
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
  return h ^ (h >> 31);
}
static inline uint64_t key1(uint64_t h) { return mix(h ^ 0x5BD1E995ULL); }
static inline uint64_t key2(uint64_t a, uint64_t b) { return mix(mix(a) ^ (b + 0x9E3779B97F4A7C15ULL)); }
static inline uint32_t tag_of(uint64_t k) { uint32_t t = (uint32_t)(k >> 16); return t ? t : 1; }

typedef struct { const void *data; Py_ssize_t len; int kind; } Str;
typedef struct { uint64_t *h; int64_t *start, *end; size_t n, cap; } Toks;

static int toks_room(Toks *t) {
  if (t->n < t->cap) return 1;
  size_t c = t->cap ? 2 * t->cap : 1024;
  uint64_t *h = realloc(t->h, c * sizeof *h); if (h) t->h = h;
  int64_t *a = realloc(t->start, c * sizeof *a); if (a) t->start = a;
  int64_t *b = realloc(t->end, c * sizeof *b); if (b) t->end = b;
  if (!h || !a || !b) return 0;
  t->cap = c;
  return 1;
}

/* Tokens of the next window from *pos: up to `window` whitespace-separated words (0: all) and 8 * window tokens, so that text
   without spaces (compact JSON) is split too. 0 = out of memory. One copy per
   string width. The running hash restarts at each token; its last value is stored where the token ends. */
#define SCANNER(NAME, CP)                                                                      \
  static int NAME(const Str *s, Py_ssize_t *pos, Py_ssize_t window, Toks *t) {                 \
    const CP *d = s->data;                                                                     \
    const Py_ssize_t len = s->len;                                                             \
    Py_ssize_t i = *pos, words = 0;                                                            \
    const size_t most = window ? 8 * (size_t)window : SIZE_MAX;                                \
    t->n = 0;                                                                                  \
    while (i < len) {                                                                          \
      while (i < len && CLS[d[i]] == SPACE) i++;                                               \
      if (i == len || (window && words == window) || t->n >= most) break;                      \
      words++;                                                                                 \
      while (i < len) {                                                                        \
        int c = CLS[d[i]];                                                                     \
        if (c == SPACE || t->n >= most) break;                                                 \
        if (!toks_room(t)) return 0;                                                           \
        uint64_t h = (FNV0 ^ d[i]) * FNVP;                                                     \
        t->start[t->n] = i++;                                                                  \
        if (c == WORD) while (i < len && CLS[d[i]] == WORD) h = (h ^ d[i++]) * FNVP;           \
        t->h[t->n] = h; t->end[t->n++] = i;                                                    \
      }                                                                                        \
    }                                                                                          \
    *pos = i;                                                                                  \
    return 1;                                                                                  \
  }
SCANNER(scan1, uint8_t)
SCANNER(scan2, uint16_t)
SCANNER(scan4, uint32_t)
static int next_window(const Str *s, Py_ssize_t *pos, Py_ssize_t window, Toks *t) {
  return s->kind == 1 ? scan1(s, pos, window, t) : s->kind == 2 ? scan2(s, pos, window, t) : scan4(s, pos, window, t);
}

typedef struct {
  const uint8_t *table; uint64_t mask; int C, stride;
  int once;                      /* count each n-gram once per window */
  int idf, mean, O;              /* columns: [idf scores x O, idf weight] if idf, then [plain scores x O] if mean */
  const float *scale, *konst;
} Model;

static inline const uint8_t *find(const Model *m, uint64_t k) {
  uint32_t tag = tag_of(k), t;
  for (uint64_t s = k & m->mask;; s = (s + 1) & m->mask) {
    const uint8_t *p = m->table + s * (uint64_t)m->stride;
    memcpy(&t, p, 4);
    if (t == tag) return p + 4;
    if (!t) return NULL;
  }
}

#define PROBE(C_, ADD)                                                                          \
  for (size_t q = 0; q < nk; q++) {                                                            \
    PREFETCH(m->table + (keys[q + AHEAD < nk ? q + AHEAD : q] & m->mask) * (uint64_t)m->stride);\
    const uint8_t *p = find(m, keys[q]);                                                       \
    if (p) { int16_t v[C_]; memcpy(v, p, sizeof v); ADD; n++; }                                \
  }

static void score_window(const Model *m, const uint64_t *keys, size_t nk, double *out) {
  int64_t acc[MAXC];
  int64_t n = 0, a0 = 0, a1 = 0, a2 = 0;
  int C = m->C, O = m->O;
  for (size_t q = 0; q < nk && q < AHEAD; q++) PREFETCH(m->table + (keys[q] & m->mask) * (uint64_t)m->stride);
  if (C == 1) { PROBE(1, a0 += v[0]) }
  else if (C == 2) { PROBE(2, (a0 += v[0], a1 += v[1])) }
  else if (C == 3) { PROBE(3, (a0 += v[0], a1 += v[1], a2 += v[2])) }
  if (C <= 3) { acc[0] = a0; acc[1] = a1; acc[2] = a2; }
  else {
    memset(acc, 0, sizeof(int64_t) * (size_t)C);
    PROBE(1, { int16_t w; (void)v; for (int c = 0; c < C; c++) { memcpy(&w, p + 2 * c, 2); acc[c] += w; } })
  }
  int base = m->idf ? O + 1 : 0;
  double A = m->idf ? (double)acc[O] * m->scale[O] : 0.0;
  for (int o = 0; o < O; o++) {
    double s = m->konst[o];
    if (m->idf && A > 0) s += (double)acc[o] * m->scale[o] / sqrt(A);
    if (m->mean && n) s += (double)acc[base + o] * m->scale[base + o] / (double)n;
    out[o] = s;
  }
}

/* The distinct keys of keys[0:n], in order, into u; set is scratch room for 4n + 4 entries. */
static size_t distinct(const uint64_t *keys, size_t n, uint64_t *u, uint64_t *set) {
  size_t cap = 4, k = 0;
  while (cap < 2 * n) cap <<= 1;
  memset(set, 0, cap * sizeof *set);
  for (size_t i = 0; i < n; i++) {
    uint64_t v = keys[i] + 1; /* 0 = empty */
    size_t j = (size_t)(keys[i] >> 7) & (cap - 1);
    while (set[j] && set[j] != v) j = (j + 1) & (cap - 1);
    if (!set[j]) { set[j] = v; u[k++] = keys[i]; }
  }
  return k;
}

/* ---- texts of texts[lo:hi], referenced so the list may change meanwhile ---- */
static Str *take(PyObject *texts, Py_ssize_t lo, Py_ssize_t hi, PyObject ***refs) {
  Py_ssize_t n = hi - lo;
  if (!PyList_Check(texts) || lo < 0 || n < 0 || hi > PyList_GET_SIZE(texts)) {
    PyErr_SetString(PyExc_ValueError, "texts must be a list holding lo:hi"); return NULL;
  }
  Str *s = malloc((size_t)(n + 1) * sizeof *s);
  PyObject **r = malloc((size_t)(n + 1) * sizeof *r);
  if (!s || !r) { free(s); free(r); PyErr_NoMemory(); return NULL; }
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *o = PyList_GET_ITEM(texts, lo + i);
    if (!PyUnicode_Check(o)) {
      PyErr_Format(PyExc_TypeError, "texts must be str, got %s", Py_TYPE(o)->tp_name);
      while (i--) Py_DECREF(r[i]);
      free(s); free(r); return NULL;
    }
#if PY_VERSION_HEX < 0x030C0000
    if (PyUnicode_READY(o) < 0) { while (i--) Py_DECREF(r[i]); free(s); free(r); return NULL; }
#endif
    Py_INCREF(o); r[i] = o;
    s[i].data = PyUnicode_DATA(o); s[i].len = PyUnicode_GET_LENGTH(o); s[i].kind = (int)PyUnicode_KIND(o);
  }
  *refs = r;
  return s;
}
static void drop(Str *s, PyObject **refs, Py_ssize_t n) {
  for (Py_ssize_t i = 0; i < n; i++) Py_DECREF(refs[i]);
  free(refs); free(s);
}
static void toks_free(Toks *t) { free(t->h); free(t->start); free(t->end); }

/* build(keys: N x 6 bytes little-endian, values: N x C int16, C) -> (table bytes, entries dropped as duplicates) */
static PyObject *py_build(PyObject *self, PyObject *args) {
  Py_buffer kb, vb; int C;
  if (!PyArg_ParseTuple(args, "y*y*i", &kb, &vb, &C)) return NULL;
  Py_ssize_t N = kb.len / 6, dup = 0;
  PyObject *tab = NULL;
  if (C < 1 || C > MAXC || kb.len % 6 || vb.len != N * C * 2) { PyErr_SetString(PyExc_ValueError, "damaged dictionary: keys and values do not match"); goto done; }
  uint64_t cap = 16;
  while (cap < 2 * (uint64_t)N) cap <<= 1;
  int stride = (4 + 2 * C + 3) & ~3;
  tab = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(cap * (uint64_t)stride));
  if (!tab) goto done;
  uint8_t *T = (uint8_t *)PyBytes_AS_STRING(tab);
  const uint8_t *K = kb.buf, *V = vb.buf;
  Py_BEGIN_ALLOW_THREADS
  memset(T, 0, cap * (uint64_t)stride);
  for (Py_ssize_t i = 0; i < N; i++) {
    uint64_t k = 0; uint32_t t, tag;
    for (int b = 5; b >= 0; b--) k = k << 8 | K[6 * i + b];
    tag = tag_of(k);
    uint64_t s = k & (cap - 1);
    for (;; s = (s + 1) & (cap - 1)) {
      memcpy(&t, T + s * (uint64_t)stride, 4);
      if (!t || t == tag) break;
    }
    if (t) { dup++; continue; }
    memcpy(T + s * (uint64_t)stride, &tag, 4);
    memcpy(T + s * (uint64_t)stride + 4, V + 2 * (size_t)C * (size_t)i, 2 * (size_t)C);
  }
  Py_END_ALLOW_THREADS
done:
  PyBuffer_Release(&kb); PyBuffer_Release(&vb);
  if (!tab) return NULL;
  return Py_BuildValue("Nn", tab, dup);
}

static int get_model(PyObject *t, Model *m) { /* (table, C, idf, mean, O, scale float32 bytes, const float32 bytes, once) */
  const char *tb, *sc, *co; Py_ssize_t tn, sn, cn;
  if (!PyArg_ParseTuple(t, "y#iiiiy#y#i", &tb, &tn, &m->C, &m->idf, &m->mean, &m->O, &sc, &sn, &co, &cn, &m->once)) return 0;
  m->stride = (4 + 2 * m->C + 3) & ~3;
  uint64_t cap = (uint64_t)tn / (uint64_t)m->stride;
  if (m->C < 1 || m->C > MAXC || m->O < 1 || m->C != (m->idf ? m->O + 1 : 0) + (m->mean ? m->O : 0) || sn != 4 * m->C || cn != 4 * m->O
      || !cap || (cap & (cap - 1)) || cap * (uint64_t)m->stride != (uint64_t)tn) {
    PyErr_SetString(PyExc_ValueError, "damaged dictionary: inconsistent sizes"); return 0;
  }
  m->table = (const uint8_t *)tb; m->mask = cap - 1; m->scale = (const float *)sc; m->konst = (const float *)co;
  return 1;
}

/* score(texts, lo, hi, models, window, out: float32 [hi-lo, sum O], span: int64 [hi-lo, len(models), 2]) */
static PyObject *py_score(PyObject *self, PyObject *args) {
  PyObject *texts, *models; Py_ssize_t lo, hi, window; Py_buffer ob, sb;
  if (!PyArg_ParseTuple(args, "OnnO!nw*w*", &texts, &lo, &hi, &PyTuple_Type, &models, &window, &ob, &sb)) return NULL;
  Py_ssize_t nm = PyTuple_GET_SIZE(models), n = hi - lo, width = 0;
  Model *M = calloc((size_t)nm + 1, sizeof *M);
  Str *s = NULL; PyObject **refs = NULL; int ok = M != NULL;
  if (!M) PyErr_NoMemory();
  for (Py_ssize_t i = 0; ok && i < nm; i++) { ok = get_model(PyTuple_GET_ITEM(models, i), &M[i]); if (ok) width += M[i].O; }
  if (ok && (ob.len != 4 * n * width || sb.len != 16 * n * nm || window < 0)) { PyErr_SetString(PyExc_ValueError, "output sizes"); ok = 0; }
  if (ok) ok = (s = take(texts, lo, hi, &refs)) != NULL;
  if (ok) {
    float *out = ob.buf; int64_t *span = sb.buf; int mem = 1;
    Py_BEGIN_ALLOW_THREADS
    Toks t = {0}; uint64_t *keys = NULL; size_t kcap = 0; double r[MAXC]; int once = 0;
    for (Py_ssize_t m = 0; m < nm; m++) once |= M[m].once;
    for (Py_ssize_t d = 0; mem && d < n; d++) {
      Py_ssize_t pos = 0; int first = 1;
      do {
        if (!next_window(&s[d], &pos, window, &t)) { mem = 0; break; }
        if (!first && !t.n) break; /* trailing space */
        if (2 * t.n + 1 > kcap) { /* keys, then (for once) the distinct keys, then their hash set */
          size_t c = 4 * t.n + 64;
          uint64_t *k = realloc(keys, (once ? 6 * c + 8 : c) * sizeof *k);
          if (!k) { mem = 0; break; }
          keys = k; kcap = c;
        }
        size_t nk = 0;
        for (size_t i = 0; i < t.n; i++) keys[nk++] = key1(t.h[i]) & KEY48;
        for (size_t i = 0; i + 1 < t.n; i++) keys[nk++] = key2(t.h[i], t.h[i + 1]) & KEY48;
        size_t nu = once ? distinct(keys, nk, keys + kcap, keys + 2 * kcap) : 0;
        float *o = out + d * width;
        for (Py_ssize_t m = 0; m < nm; m++) {
          if (M[m].once) score_window(&M[m], keys + kcap, nu, r); else score_window(&M[m], keys, nk, r);
          if (first || (M[m].O == 1 && (float)r[0] > o[0])) {
            for (int j = 0; j < M[m].O; j++) o[j] = (float)r[j];
            span[2 * (d * nm + m)] = t.n ? t.start[0] : 0;
            span[2 * (d * nm + m) + 1] = t.n ? t.end[t.n - 1] : 0;
          }
          o += M[m].O;
        }
        first = 0;
      } while (pos < s[d].len);
    }
    toks_free(&t); free(keys);
    Py_END_ALLOW_THREADS
    if (!mem) { PyErr_NoMemory(); ok = 0; }
    drop(s, refs, n);
  }
  free(M); PyBuffer_Release(&ob); PyBuffer_Release(&sb);
  if (!ok) return NULL;
  Py_RETURN_NONE;
}

/* tokens(texts, lo, hi, window) -> bytes of int64 rows (text index, start, end, key of the token, key of the pair with the next
   token of the same window or -1); keys are the 48-bit ones. For training and for explaining a score. */
static PyObject *py_tokens(PyObject *self, PyObject *args) {
  PyObject *texts; Py_ssize_t lo, hi, window;
  if (!PyArg_ParseTuple(args, "Onnn", &texts, &lo, &hi, &window)) return NULL;
  PyObject **refs; Str *s = take(texts, lo, hi, &refs);
  if (!s) return NULL;
  int64_t *R = NULL; size_t nr = 0, cap = 0; int mem = 1;
  Py_BEGIN_ALLOW_THREADS
  Toks t = {0};
  for (Py_ssize_t d = 0; mem && d < hi - lo; d++) {
    Py_ssize_t pos = 0;
    while (pos < s[d].len) {
      if (!next_window(&s[d], &pos, window, &t)) { mem = 0; break; }
      if (nr + t.n > cap) {
        size_t c = 2 * (nr + t.n) + 1024;
        int64_t *x = realloc(R, c * 5 * sizeof *x);
        if (!x) { mem = 0; break; }
        R = x; cap = c;
      }
      for (size_t i = 0; i < t.n; i++, nr++) {
        int64_t *r = R + 5 * nr;
        r[0] = lo + d; r[1] = t.start[i]; r[2] = t.end[i];
        r[3] = (int64_t)(key1(t.h[i]) & KEY48);
        r[4] = i + 1 < t.n ? (int64_t)(key2(t.h[i], t.h[i + 1]) & KEY48) : -1;
      }
    }
  }
  toks_free(&t);
  Py_END_ALLOW_THREADS
  drop(s, refs, hi - lo);
  PyObject *b = mem ? PyBytes_FromStringAndSize((const char *)R, (Py_ssize_t)(nr * 5 * sizeof *R)) : PyErr_NoMemory();
  free(R);
  return b;
}

/* find(model, keys: int64 buffer) -> bytes: C int16 per key, then one uint8 per key (1 = found) */
static PyObject *py_find(PyObject *self, PyObject *args) {
  PyObject *mt; Py_buffer kb; Model m;
  if (!PyArg_ParseTuple(args, "O!y*", &PyTuple_Type, &mt, &kb)) return NULL;
  if (!get_model(mt, &m)) { PyBuffer_Release(&kb); return NULL; }
  Py_ssize_t n = kb.len / 8;
  PyObject *b = PyBytes_FromStringAndSize(NULL, n * (2 * m.C + 1));
  if (b) {
    char *v = PyBytes_AS_STRING(b), *hit = v + n * 2 * m.C;
    memset(v, 0, (size_t)(n * (2 * m.C + 1)));
    for (Py_ssize_t i = 0; i < n; i++) {
      int64_t k; memcpy(&k, (const char *)kb.buf + 8 * i, 8);
      const uint8_t *p = k < 0 ? NULL : find(&m, (uint64_t)k);
      if (p) { memcpy(v + i * 2 * m.C, p, 2 * (size_t)m.C); hit[i] = 1; }
    }
  }
  PyBuffer_Release(&kb);
  return b;
}

static PyMethodDef METHODS[] = {
  {"build", py_build, METH_VARARGS, "build(keys, values, C) -> (table, duplicates)"},
  {"score", py_score, METH_VARARGS, "score(texts, lo, hi, models, window, out, span)"},
  {"tokens", py_tokens, METH_VARARGS, "tokens(texts, lo, hi, window) -> int64 rows"},
  {"find", py_find, METH_VARARGS, "find(model, keys) -> values and found flags"},
  {NULL, NULL, 0, NULL}};
static struct PyModuleDef MOD = {PyModuleDef_HEAD_INIT, "_ngram", "n-gram dictionary lookup for ilogs.classify", -1, METHODS, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__ngram(void) {
  if (!CLS) {
    CLS = malloc(0x110000);
    if (!CLS) return PyErr_NoMemory();
    size_t n = sizeof CLASS_RUNS / sizeof *CLASS_RUNS;
    for (size_t i = 0; i < n; i++) {
      uint32_t a = CLASS_RUNS[i] >> 2, b = i + 1 < n ? CLASS_RUNS[i + 1] >> 2 : 0x110000;
      memset(CLS + a, (int)(CLASS_RUNS[i] & 3), b - a);
    }
  }
  return PyModule_Create(&MOD);
}
