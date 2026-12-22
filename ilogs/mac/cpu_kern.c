// ilogs CPU engine kernels, compiled at first use for this machine (cpu_kern.py: -O3 -march=native, OpenMP).
//
// attend: exact integer attention of a step's rows (cpu.IV2CPU._attend_batch's integers: q8 . K, the int-v3 softmax
// polynomial, P . V, the rounded division by l). One task per (cache slot, kv head) reads the slot's int8 keys and values
// once for all its rows and the kv head's G query heads (in blocks of QB). Layouts (int8 cache, cpu.CCache "i8" form):
//   K4 [slots, HK, NS / 16, 32, 16, 4]  4 consecutive d of key k (dot-product groups; a 16-key group's 2 KB contiguous)       KS [slots, HK, NS] int32 sum_d K[k][d]
//   V4 [slots, HK, NS / 4, 128, 4]  4 consecutive keys at each d                   kpos [slots, NS] int64 (-1: empty)
// NS (the stride) is a multiple of 16; the first NK keys (a multiple of 16) are read.
// x86 AVX-512 VNNI: vpdpbusd (u8 x s8): q . K = sum (q + 128) K - 128 sum K; P (< 4096) = 64 ph + pl (6-bit halves).
// ARM dot product: sdot (s8 x s8) on the same layouts. Else plain C. Every path gives the same integers.
// byte offset of key k's 4-byte group dg in a (slot, kv head)'s K4 (k from a 16-aligned base)
#define KIX(dg, k) (((((int64_t)(k)) >> 4) * 32 + (dg)) * 64 + (((int64_t)(k)) & 15) * 4)
#ifndef VNNI_ASM
#define VNNI_ASM 1                                          // tile_p_ as asm blocks (x86 VNNI; 512 KB zip, 16 cores: -7%)
#endif
#define _GNU_SOURCE                                         // sched_setaffinity, CPU_SET (Linux)
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#include <immintrin.h>
#define KERN_VNNI 1
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define KERN_SDOT 1
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(KERN_I8MM_ON) // opt-in: no faster than sdot on an M5 (65-70 GMAC/s a core)
#define KERN_I8MM 1                                         // smmla: GEMM weights packed [N / 32, K / 8, 32, 8] (kern_kg 8)
#endif
#endif

#define HD 128
#define QB 8
#ifndef CW_PF
#define CW_PF 2                                             // heads+cache: write-prefetch the cache lines of the task CW_PF ahead
#endif
#ifndef AQF
#define AQF 1                                               // step_native: A quant fused into the attention tasks
#endif
#ifndef HCF                                                 // step_native: heads+cache in the attention tasks when each
#if defined(KERN_VNNI)                                      // (slot, kv head) is one task of at most HCF_TMAX rows (unzip):
#define HCF 1                                               // one barrier less a layer (zip's long tasks: slower). x86 only:
#else                                                       // Mac CPU unzip 30% slower with it (Apple, 2026-12-21)
#define HCF 0
#endif
#endif
#ifndef HCF_TMAX
#define HCF_TMAX 16
#endif
#ifndef ASPLIT
#define ASPLIT 8                                            // attention: split tasks below ASPLIT tasks a thread
#endif
#ifndef PV_SKIP
#define PV_SKIP 1                                           // attention P.V: skip 4-key groups whose P is 0 for every query
#endif
#ifndef ATASK_PF
#define ATASK_PF 1                                          // attention: a task's K / V lines all prefetched at its start
#endif
#ifndef APF_K
#define APF_K 4                                             // attention: 16-key groups of K prefetched ahead (x86)
#endif
#ifndef APF_V
#define APF_V 16                                            // attention: 4-key groups of V prefetched ahead (x86)
#endif
#define KCH 2048

// Thread placement (Linux): OpenMP worker t pinned to cpus[t] (one logical CPU per physical core) once; the calling thread
// pinned to cpus[0] only while an entry point runs, then restored (threads it creates later must not inherit one CPU).
// Unpinned, two of the team's threads can share a core and every barrier waits on them (Xeon 8468V, 48 rows, layer_pre:
// 108 us pinned, 150 us in some calls unpinned).
#if defined(__linux__) && defined(_OPENMP)
#include <omp.h>
#include <sched.h>
static cpu_set_t pin_master_set;
static int pin_on = 0;
int kern_pin(const int64_t *cpus, int64_t n) {
    int bad = 0;
#pragma omp parallel num_threads(n) reduction(| : bad)
    {
        const int t = omp_get_thread_num();
        if (t > 0) {
            cpu_set_t c;
            CPU_ZERO(&c);
            CPU_SET((int)cpus[t], &c);
            bad |= sched_setaffinity(0, sizeof c, &c) != 0;
        }
    }
    CPU_ZERO(&pin_master_set);
    CPU_SET((int)cpus[0], &pin_master_set);
    pin_on = !bad;
    return bad ? -1 : 0;
}
#define PIN_ENTER cpu_set_t pin_saved_; const int pinned_ = pin_on && sched_getaffinity(0, sizeof pin_saved_, &pin_saved_) == 0 && sched_setaffinity(0, sizeof pin_master_set, &pin_master_set) == 0;
#define PIN_LEAVE if (pinned_) sched_setaffinity(0, sizeof pin_saved_, &pin_saved_);
#else
int kern_pin(const int64_t *cpus, int64_t n) { (void)cpus; (void)n; return -1; }
#define PIN_ENTER
#define PIN_LEAVE
#endif

// NUMA (Linux, two nodes): the team's threads [0, knuma_n0) run on the first node, the rest on the second; the KV caches'
// slots [0, knuma_sb) live on the first node and the rest on the second (kern_numa_bind). attend_b then hands each node's
// threads the tasks of its own slots first, then the other node's. Placement only: every task runs once either way.
static int64_t knuma_n0 = 0, knuma_sb = 0;
void kern_numa_set(int64_t n0, int64_t sb) { knuma_n0 = n0; knuma_sb = sb; }
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
int kern_numa_bind(void *p, int64_t bytes, int64_t node) {   // move the whole pages inside [p, p + bytes) to node
    const uintptr_t pg = 4096, a = ((uintptr_t)p + pg - 1) & ~(pg - 1), b = ((uintptr_t)p + (uintptr_t)bytes) & ~(pg - 1);
    if (b <= a || node < 0 || node >= 64) return 0;
    unsigned long mask = 1UL << node;
    return syscall(SYS_mbind, (void *)a, (unsigned long)(b - a), 2 /* MPOL_BIND */, &mask, 64UL, 2 /* MPOL_MF_MOVE */) ? -1 : 0;
}
#else
int kern_numa_bind(void *p, int64_t bytes, int64_t node) { (void)p; (void)bytes; (void)node; return -1; }
#endif

const char *kern_isa(void) {
#if defined(KERN_VNNI)
    return "avx512-vnni";
#elif defined(KERN_I8MM)
    return "arm-i8mm";
#elif defined(KERN_SDOT) && defined(__ARM_FEATURE_SME) && defined(__APPLE__) && !defined(KERN_SME_OFF)
    return "arm-dotprod+sme";
#elif defined(KERN_SDOT)
    return "arm-dotprod";
#else
    return "c";
#endif
}
// Weight prep (cpu_kern.Native, once per model): int8 W [K, N] row-major -> CS [K / blk, N] int32 column sums per blk
// rows, AS [N] int32 column sums of |w| (NULL: none), P [N / 32, K / kg, 32, kg] (cpu_kern._pack; NULL: none). Same
// integers as the torch reductions; one pass over W per 32-column block (torch: ~220 ms a layer of v21.1, 2.9 s cold).
void kern_wprep(const int8_t *W, int64_t K, int64_t N, int64_t blk, int64_t kg, int32_t *CS, int32_t *AS, int8_t *P) {
#pragma omp parallel for schedule(dynamic, 4)
    for (int64_t cb = 0; cb < N / 32; cb++) {
        int32_t cs[32], as[32];
        for (int j = 0; j < 32; j++) as[j] = 0;
        for (int64_t k0 = 0; k0 < K; k0 += blk) {
            for (int j = 0; j < 32; j++) cs[j] = 0;
            for (int64_t k = k0; k < k0 + blk; k++) {
                const int8_t *w = W + k * N + cb * 32;
                int8_t *pp = P ? P + (cb * (K / kg) + k / kg) * 32 * kg + k % kg : NULL;
                for (int j = 0; j < 32; j++) {
                    cs[j] += w[j]; as[j] += w[j] < 0 ? -w[j] : w[j];
                    if (pp) pp[j * kg] = w[j];
                }
            }
            for (int j = 0; j < 32; j++) CS[(k0 / blk) * N + cb * 32 + j] = cs[j];
        }
        if (AS) for (int j = 0; j < 32; j++) AS[cb * 32 + j] = as[j];
    }
}

int kern_kg(void) {                                         // k per packed group of the GEMM weights: [N / 32, K / kg, 32, kg]
#if defined(KERN_I8MM)
    return 8;
#else
    return 4;
#endif
}

static inline int vis_(int64_t kk, int64_t p, int64_t w, int64_t sinks) {
    return kk >= 0 && kk <= p && (kk >= p - (w - 1) || kk < sinks);
}

#ifdef _OPENMP
int omp_get_thread_num(void);                               // declared here: Apple clang + torch's libomp has no omp.h
int omp_get_num_threads(void);
static inline int64_t kth_(void) { return omp_get_thread_num(); }
static inline int64_t knt_(void) { return omp_get_num_threads(); }
#else
static inline int64_t kth_(void) { return 0; }
static inline int64_t knt_(void) { return 1; }
#endif
// Teams: one OpenMP region per call (step_native: per step, every layer), its threads synchronised by a spin barrier and
// work split by hand (KFOR: static ranges, KDFOR: chunks from a shared counter). libomp's barrier and fork cost 15-50 us
// on an M5 Max (6-18 threads), the spin barrier 0.4-0.7 us; a step has ~130 barriers.
typedef struct {
    _Alignas(128) int64_t cnt;
    _Alignas(128) int64_t gen;
    _Alignas(128) int64_t q[2];                             // KDFOR counters, alternating (a barrier between two loops)
    _Alignas(128) int64_t qn0[2];                           // attend_b's per-node counters (two NUMA nodes), alternating
    _Alignas(128) int64_t qn1[2];
    _Alignas(128) int64_t err;
} kshared_t;
typedef struct { int64_t it, nt, seq; kshared_t *sh; int32_t *Y; int8_t *Xp;        // Y, Xp: SME scratch or NULL
                 const void *Ln; } kt_t;                    // Ln: the layer after this one (step_native) or NULL
static inline void kpause_(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
#ifdef KERN_PROF
double kwt_[512 * 8];                                       // per thread: seconds spun in kbar_ (padded to a line)
double omp_get_wtime(void);
#endif
static inline void kbar_(kt_t *k) {                         // sense by generation: the last arrival bumps gen
    if (k->nt <= 1) return;
#ifdef KERN_PROF
    const double kw0_ = omp_get_wtime();
#endif
    kshared_t *b = k->sh;
    const int64_t g = __atomic_load_n(&b->gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&b->cnt, 1, __ATOMIC_ACQ_REL) == k->nt) {
        __atomic_store_n(&b->cnt, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&b->gen, g + 1, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&b->gen, __ATOMIC_ACQUIRE) == g) kpause_();
    }
#ifdef KERN_PROF
    kwt_[k->it * 8] += omp_get_wtime() - kw0_;
#endif
}
static inline int64_t kdyn_(kt_t *k) {                      // the next dynamic loop's counter; thread 0 clears the other one
    const int64_t j = k->seq++ & 1;
    if (k->it == 0) {
        __atomic_store_n(&k->sh->q[j ^ 1], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&k->sh->qn0[j ^ 1], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&k->sh->qn1[j ^ 1], 0, __ATOMIC_RELAXED);
    }
    return j;
}
static inline void kerr_(kt_t *k) { __atomic_store_n(&k->sh->err, 1, __ATOMIC_RELAXED); }
static inline void kmax_(int64_t *a, int64_t v) {           // *a = max(*a, v), atomically
    int64_t c = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v > c && !__atomic_compare_exchange_n(a, &c, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
#define KBAR kbar_(kt);
#define KFOR(I, N) for (int64_t I = kt->it * (N) / kt->nt, I##_e = (kt->it + 1) * (N) / kt->nt; I < I##_e; I++)
#define KDFOR(I, N, CH)                                                                                                 \
    for (int64_t kj_ = kdyn_(kt), kch_ = (CH), kn_ = (N), k0_ = __atomic_fetch_add(&kt->sh->q[kj_], kch_, __ATOMIC_RELAXED); \
         k0_ < kn_; k0_ = __atomic_fetch_add(&kt->sh->q[kj_], kch_, __ATOMIC_RELAXED))                                  \
        for (int64_t I = k0_, ke_ = k0_ + kch_ < kn_ ? k0_ + kch_ : kn_; I < ke_; I++)
// the team: a region of NT threads running the following statement with kt (this thread's id, count, shared state)
#define KTEAM(NT)                                                                                                       \
    kshared_t ksh_;                                                                                                     \
    memset(&ksh_, 0, sizeof ksh_);                                                                                      \
    const int knt0_ __attribute__((unused)) = (int)(NT);                                                                \
    _Pragma("omp parallel num_threads(knt0_)") for (kt_t kts_ = {.it = kth_(), .nt = knt_(), .seq = 0, .sh = &ksh_}, *kt = &kts_; kt; kt = NULL)
#if defined(__ARM_FEATURE_SME) && defined(__APPLE__) && !defined(KERN_SME_OFF)
#include <arm_sme.h>
#define KERN_SME 1                                          // Apple SME: GEMM and head tasks as int8 outer products into ZA,
#endif                                                      // on SME_THREADS threads; the rest take the same tasks on sdot
#ifndef SME_MIN_R                                           // (M5 Max 256 KB: zip -18%, unzip -9%)
#define SME_MIN_R 32                                        // rows from which a step's qkv / o / gu GEMMs run on SME
#endif
#ifndef SME_THREADS
#define SME_THREADS 6                                       // team threads issuing SME work (M5 Max: ~3 TMAC/s from 4-8)
#endif
#if KERN_SME
// 32 rows (packed row groups Xp0, Xp1: [K / 4, 16, 4]) x 32 columns (weights [K / 4, 32, 4]) -> Y (int32, row stride ldy)
__arm_new("za") __arm_locally_streaming static void sme_task_(const int8_t *Xp0, const int8_t *Xp1, const int8_t *Wb,
                                                               int64_t K4, int32_t *Y, int64_t ldy) {
    const svbool_t p = svptrue_b8(), p32 = svptrue_b32();
    svzero_za();
    for (int64_t k = 0; k < K4; k++) {
        const svint8_t a0 = svld1_s8(p, Xp0 + k * 64), a1 = svld1_s8(p, Xp1 + k * 64);
        const svint8_t b0 = svld1_s8(p, Wb + k * 128), b1 = svld1_s8(p, Wb + k * 128 + 64);
        svmopa_za32_s8_m(0, p, p, a0, b0);
        svmopa_za32_s8_m(1, p, p, a0, b1);
        svmopa_za32_s8_m(2, p, p, a1, b0);
        svmopa_za32_s8_m(3, p, p, a1, b1);
    }
    for (int i = 0; i < 16; i++) {
        svst1_hor_za32(0, i, p32, Y + i * ldy);
        svst1_hor_za32(1, i, p32, Y + i * ldy + 16);
        svst1_hor_za32(2, i, p32, Y + (16 + i) * ldy);
        svst1_hor_za32(3, i, p32, Y + (16 + i) * ldy + 16);
    }
}
static inline void tile_p_(const uint8_t *X, int64_t ldx, int nr, const int8_t *Wb, int64_t g0, int64_t g1,
                           const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn);
// SME threads of a team of nt: at least one thread left for sdot (the rows past the last full 32-row group)
static inline int sme_nt_(int nt) { return nt > 1 ? (SME_THREADS < nt - 1 ? SME_THREADS : nt - 1) : 0; }
// Y [R32, N] int32 = X [R, K] (int8 rows, stride ldx) . W (packed [N / 32, K / 4, 32, 4]); every team thread packs,
// sme_nt_ threads take 32 x 32 tasks on SME, the rest the same tasks with sdot tiles and the rows past the last full
// 32-row group; ends with a barrier.
static void sme_gemm_(kt_t *kt, const uint8_t *X, int64_t ldx, int64_t R, int64_t K, const int8_t *W, int64_t N, int32_t *Y,
                      const int32_t *CS) {
    const int64_t Rf = R / 32, K4 = K / 4, NB = N / 32;    // full 32-row groups: any thread; the rest rows: sdot threads
    int8_t *Xp = kt->Xp;
    KFOR(g, 2 * Rf) {
        int8_t *dst = Xp + g * K * 16;
        for (int i = 0; i < 16; i++) {
            const int8_t *src = (const int8_t *)X + (g * 16 + i) * ldx;
            for (int64_t k = 0; k < K4; k++) memcpy(dst + (k * 16 + i) * 4, src + 4 * k, 4);
        }
    }
    kbar_(kt);
    const int64_t j = kdyn_(kt), ntask = Rf * NB;
    const int sme = kt->it < sme_nt_(kt->nt);
    if (!sme)                                               // the partial row group's column blocks first
        for (;;) {
            const int64_t cb = __atomic_fetch_add(&kt->sh->qn0[j], 1, __ATOMIC_RELAXED);
            if (cb >= NB || Rf * 32 >= R) break;
            for (int64_t r0 = Rf * 32; r0 < R; r0 += 8) {
                const int nr = (int)(R - r0 < 8 ? R - r0 : 8);
                int32_t tt[8][32];
                tile_p_(X + r0 * ldx, ldx, nr, W + cb * 32 * K, 0, K4, CS + cb * 32, tt, NULL, 0, 1);
                for (int r = 0; r < nr; r++) memcpy(Y + (r0 + r) * N + cb * 32, tt[r], sizeof(int32_t) * 32);
            }
        }
    for (;;) {
        const int64_t t = __atomic_fetch_add(&kt->sh->q[j], 1, __ATOMIC_RELAXED);
        if (t >= ntask) break;
        const int64_t cb = t / Rf, rg = t % Rf;             // a column block's tasks together (its weights cached)
        if (sme)
            sme_task_(Xp + 2 * rg * K * 16, Xp + (2 * rg + 1) * K * 16, W + cb * 32 * K, K4, Y + rg * 32 * N + cb * 32, N);
        else
            for (int64_t r0 = rg * 32; r0 < rg * 32 + 32; r0 += 8) {
                int32_t tt[8][32];
                tile_p_(X + r0 * ldx, ldx, 8, W + cb * 32 * K, 0, K4, CS + cb * 32, tt, NULL, 0, 1);
                for (int r = 0; r < 8; r++) memcpy(Y + (r0 + r) * N + cb * 32, tt[r], sizeof(int32_t) * 32);
            }
    }
    kbar_(kt);
}
#ifndef SME_DOWN
#define SME_DOWN 1                                          // the down GEMM's 128-deep blocks on the hybrid queue (dblock)
#endif
#ifndef SME_DOWN_MIN
#define SME_DOWN_MIN 128                                    // from this many rows (an unzip step's 1-2 groups: slower)
#endif
// 32 x 32 task over K4 groups in blocks of 32 groups (128 k): Yb [K4 / 32][32][32] int32, one block's sums each
__arm_new("za") __arm_locally_streaming static void sme_task_blk_(const int8_t *Xp0, const int8_t *Xp1, const int8_t *Wb,
                                                                   int64_t K4, int32_t *Yb) {
    const svbool_t p = svptrue_b8(), p32 = svptrue_b32();
    for (int64_t b = 0; b < K4 / 32; b++) {
        svzero_za();
        for (int64_t k = b * 32; k < b * 32 + 32; k++) {
            const svint8_t a0 = svld1_s8(p, Xp0 + k * 64), a1 = svld1_s8(p, Xp1 + k * 64);
            const svint8_t b0 = svld1_s8(p, Wb + k * 128), b1 = svld1_s8(p, Wb + k * 128 + 64);
            svmopa_za32_s8_m(0, p, p, a0, b0);
            svmopa_za32_s8_m(1, p, p, a0, b1);
            svmopa_za32_s8_m(2, p, p, a1, b0);
            svmopa_za32_s8_m(3, p, p, a1, b1);
        }
        int32_t *Y = Yb + b * 1024;
        for (int i = 0; i < 16; i++) {
            svst1_hor_za32(0, i, p32, Y + i * 32);
            svst1_hor_za32(1, i, p32, Y + i * 32 + 16);
            svst1_hor_za32(2, i, p32, Y + (16 + i) * 32);
            svst1_hor_za32(3, i, p32, Y + (16 + i) * 32 + 16);
        }
    }
}
// the down GEMM of dblock 128 into acc int64 [R, dm]: acc[r][j] = sum_b (d8 row r, block b) . (W column j, block b) << e[r][b]
// (layer_post_b's per-tile loop; the same integers); sme_nt_ threads take full 32-row groups on SME, the rest sdot
static void sme_down_(kt_t *kt, const uint8_t *X, int64_t R, int64_t K, const int8_t *W, int64_t N, const int32_t *CS,
                      const int64_t *e, int64_t *acc) {
    const int64_t Rf = R / 32, K4 = K / 4, NB = N / 32, nb = K / 128;
    int8_t *Xp = kt->Xp;
    KFOR(g, 2 * Rf) {
        int8_t *dst = Xp + g * K * 16;
        for (int i = 0; i < 16; i++) {
            const int8_t *src = (const int8_t *)X + (g * 16 + i) * K;
            for (int64_t k = 0; k < K4; k++) memcpy(dst + (k * 16 + i) * 4, src + 4 * k, 4);
        }
    }
    kbar_(kt);
    const int64_t j = kdyn_(kt), ntask = Rf * NB;
    const int sme = kt->it < sme_nt_(kt->nt);
    int32_t *Yb = sme ? malloc(sizeof(int32_t) * nb * 1024) : NULL;
    if (sme && !Yb) kerr_(kt);
    for (int pass = sme; pass < 2; pass++)                  // sdot threads: the partial group first (qn0), then full groups
        for (;;) {
            const int64_t t = __atomic_fetch_add(pass ? &kt->sh->q[j] : &kt->sh->qn0[j], 1, __ATOMIC_RELAXED);
            if (pass ? t >= ntask : (t >= NB || Rf * 32 >= R)) break;
            const int64_t cb = pass ? t / Rf : t, ra = pass ? t % Rf * 32 : Rf * 32, rb_ = pass ? ra + 32 : R;
            if (sme && Yb) {
                sme_task_blk_(Xp + (ra / 16) * K * 16, Xp + (ra / 16 + 1) * K * 16, W + cb * 32 * K, K4, Yb);
                for (int64_t r = ra; r < rb_; r++) {
                    int64_t a[32] = {0};
                    for (int64_t b = 0; b < nb; b++) {
                        const int64_t ee = e[r * nb + b];
                        const int32_t *y = Yb + b * 1024 + (r - ra) * 32;
                        for (int jj = 0; jj < 32; jj++) a[jj] += (int64_t)((uint64_t)(int64_t)y[jj] << ee);   // shl_ (below)
                    }
                    memcpy(acc + r * N + cb * 32, a, sizeof a);
                }
            } else
                for (int64_t r0 = ra; r0 < rb_; r0 += 8) {
                    const int nr = (int)(rb_ - r0 < 8 ? rb_ - r0 : 8);
                    int64_t a[8][32];
                    memset(a, 0, sizeof a);
                    for (int64_t b = 0; b < nb; b++) {
                        int32_t tt[8][32];
                        tile_p_(X + r0 * K, K, nr, W + cb * 32 * K, b * 32, (b + 1) * 32, CS + b * N + cb * 32, tt, NULL, 0, 1);
                        for (int r = 0; r < nr; r++) {
                            const int64_t ee = e[(r0 + r) * nb + b];
                            for (int jj = 0; jj < 32; jj++) a[r][jj] += (int64_t)((uint64_t)(int64_t)tt[r][jj] << ee);
                        }
                    }
                    for (int r = 0; r < nr; r++) memcpy(acc + (r0 + r) * N + cb * 32, a[r], sizeof a[r]);
                }
        }
    free(Yb);
    kbar_(kt);
}
static inline void ytile_(const int32_t *Y, int64_t ldy, int nr, int32_t t[8][32]) {
    for (int r = 0; r < nr; r++) memcpy(t[r], Y + r * ldy, sizeof(int32_t) * 32);
}
#define KTILE(SME, LDY, C0, T, CALL) if (SME) ytile_(kt->Y + r0 * (LDY) + (C0), LDY, nr, T); else CALL
#else
#define KTILE(SME, LDY, C0, T, CALL) CALL
#endif

// one query's int-v3 softmax over keys 0 .. NK - 1 (branch-free, vectorised): P_k = 64 ha[k] + la[k] (0 for keys it may not
// see), returns sum P. Equal to the scalar form: distances past 2047 (after the shift) give P = 0 either way (y > 0 for
// f < 64, a < 2^12), so dd is clamped to [0, 2047] and the polynomial runs in int32.
static int64_t softmax_row_(const int32_t *sa, const int64_t *kp, const int64_t (*rg)[2], int nr, int64_t p, int64_t w,
                            int64_t sinks, int64_t sh, int64_t C1_, int64_t C2_, int64_t C3_, uint8_t *ha, uint8_t *la) {
    int32_t m = INT32_MIN;                                  // over the key slot ranges rg[0 .. nr - 1] (att_ranges_)
    const int64_t lo = p - (w - 1);
    for (int ri = 0; ri < nr; ri++)
#pragma omp simd reduction(max : m)
    for (int64_t k = rg[ri][0]; k < rg[ri][1]; k++) {
        const int64_t kk = kp[k];
        const int v = kk >= 0 && kk <= p && (kk >= lo || kk < sinks);
        const int32_t x = v ? sa[k] : INT32_MIN;
        m = x > m ? x : m;
    }
    const int32_t C1 = (int32_t)C1_, C2 = (int32_t)C2_, C3 = (int32_t)C3_;
    int64_t L = 0;
#define SOFT_BODY(DD) \
    for (int64_t k = r0_; k < r1_; k++) { \
        const int64_t kk = kp[k]; \
        const int v = kk >= 0 && kk <= p && (kk >= lo || kk < sinks); \
        const int64_t d = (int64_t)m - sa[k]; \
        int64_t dd = (DD); \
        dd = dd < 0 ? 0 : (dd > 2047 ? 2047 : dd); \
        const int32_t di = (int32_t)dd, e = di >> 6, f = di & 63; \
        const int32_t y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6); \
        int32_t a_ = y >> 3; \
        a_ = a_ > 4095 ? 4095 : a_; \
        const int32_t P = v ? (a_ >> e) : 0; \
        ha[k] = (uint8_t)(P >> 6); la[k] = (uint8_t)(P & 63); L += P; \
    }
    for (int ri = 0; ri < nr; ri++) {
        const int64_t r0_ = rg[ri][0], r1_ = rg[ri][1];
        if (sh >= 0) {
#pragma omp simd reduction(+ : L)
            SOFT_BODY(d >> sh)
        } else {
            const int64_t ls = -sh;
#pragma omp simd reduction(+ : L)
            SOFT_BODY((int64_t)((uint64_t)d << ls))
        }
    }
#undef SOFT_BODY
    return L;
}

#if defined(KERN_VNNI)
// attention inner loops with NQ x KG (scores) or 2 NQ x DG (P . V) independent accumulator chains: the dot product's
// latency is 5 cycles and an unzip task has only ~3 queries, so one chain per query runs at a fifth of the peak
static inline __attribute__((always_inline)) void sc_blk_(const int NQ, const int KG, uint32_t (*qu)[32], const int8_t *Kb,
                                                          const int32_t *ks, int64_t NS, int64_t k0, int32_t *s) {
    __m512i acc[QB][4];
#pragma GCC unroll 8
    for (int a = 0; a < NQ; a++)
#pragma GCC unroll 4
        for (int g = 0; g < KG; g++) acc[a][g] = _mm512_setzero_si512();
    for (int dg = 0; dg < 32; dg++) {
        __m512i kv[4];
#pragma GCC unroll 4
        for (int g = 0; g < KG; g++) kv[g] = _mm512_loadu_si512((const void *)(Kb + KIX(dg, k0 + 16 * g)));
#pragma GCC unroll 8
        for (int a = 0; a < NQ; a++) {
            const __m512i xb = _mm512_set1_epi32((int)qu[a][dg]);
#pragma GCC unroll 4
            for (int g = 0; g < KG; g++) acc[a][g] = _mm512_dpbusd_epi32(acc[a][g], xb, kv[g]);
        }
    }
#pragma GCC unroll 4
    for (int g = 0; g < KG; g++) {
        const __m512i c = _mm512_slli_epi32(_mm512_loadu_si512((const void *)(ks + k0 + 16 * g)), 7);
#pragma GCC unroll 8
        for (int a = 0; a < NQ; a++) _mm512_storeu_si512((void *)(s + a * NS + k0 + 16 * g), _mm512_sub_epi32(acc[a][g], c));
    }
}
static inline __attribute__((always_inline)) void sc_run_(const int NQ, const int KG, uint32_t (*qu)[32], const int8_t *Kb,
                                                          const int32_t *ks, int64_t NS, int64_t NK, int32_t *s) {
    int64_t k0 = 0;
    for (; k0 + 16 * KG <= NK; k0 += 16 * KG) sc_blk_(NQ, KG, qu, Kb, ks, NS, k0, s);
    for (; k0 < NK; k0 += 16) sc_blk_(NQ, 1, qu, Kb, ks, NS, k0, s);
}
static void sc_vnni_(int nq, uint32_t (*qu)[32], const int8_t *Kb, const int32_t *ks, int64_t NS, int64_t NK, int32_t *s) {
    switch (nq) {
    case 1: sc_run_(1, 4, qu, Kb, ks, NS, NK, s); break;
    case 2: sc_run_(2, 4, qu, Kb, ks, NS, NK, s); break;
    case 3: sc_run_(3, 2, qu, Kb, ks, NS, NK, s); break;
    case 4: sc_run_(4, 2, qu, Kb, ks, NS, NK, s); break;
    case 5: sc_run_(5, 1, qu, Kb, ks, NS, NK, s); break;
    case 6: sc_run_(6, 1, qu, Kb, ks, NS, NK, s); break;
    case 7: sc_run_(7, 1, qu, Kb, ks, NS, NK, s); break;
    default: sc_run_(8, 1, qu, Kb, ks, NS, NK, s); break;
    }
}
// A[a][(db0 + d) 16 + i] += sum over the 4-key groups gl[0 .. ng - 1] (first key of each) of (64 ph + pl) V, for d < DG
static inline __attribute__((always_inline)) void pv_blk_(const int NQ, const int DG, const uint8_t *ph, const uint8_t *pl,
                                                          int64_t NS, const int8_t *Vb, int db0, const int32_t *gl, int64_t ng,
                                                          int64_t (*A)[HD]) {
    __m512i hi[QB][4], lo[QB][4];
#pragma GCC unroll 8
    for (int a = 0; a < NQ; a++)
#pragma GCC unroll 4
        for (int d = 0; d < DG; d++) hi[a][d] = lo[a][d] = _mm512_setzero_si512();
    for (int64_t gi = 0; gi < ng; gi++) {
        const int64_t k = gl[gi];
        __m512i v[4];
#pragma GCC unroll 4
        for (int d = 0; d < DG; d++) v[d] = _mm512_loadu_si512((const void *)(Vb + (k / 4 * HD + (db0 + d) * 16) * 4));
#pragma GCC unroll 8
        for (int a = 0; a < NQ; a++) {
            int32_t hq, lq;
            memcpy(&hq, ph + a * NS + k, 4); memcpy(&lq, pl + a * NS + k, 4);
            const __m512i hb = _mm512_set1_epi32(hq), lb = _mm512_set1_epi32(lq);
#pragma GCC unroll 4
            for (int d = 0; d < DG; d++) {
                hi[a][d] = _mm512_dpbusd_epi32(hi[a][d], hb, v[d]);
                lo[a][d] = _mm512_dpbusd_epi32(lo[a][d], lb, v[d]);
            }
        }
    }
#pragma GCC unroll 8
    for (int a = 0; a < NQ; a++)
#pragma GCC unroll 4
        for (int d = 0; d < DG; d++) {
            int64_t *Ad = A[a] + (db0 + d) * 16;
            const __m512i h0 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(hi[a][d]));
            const __m512i h1 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(hi[a][d], 1));
            const __m512i l0 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(lo[a][d]));
            const __m512i l1 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(lo[a][d], 1));
            _mm512_storeu_si512((void *)Ad, _mm512_add_epi64(_mm512_loadu_si512((const void *)Ad),
                                                             _mm512_add_epi64(_mm512_slli_epi64(h0, 6), l0)));
            _mm512_storeu_si512((void *)(Ad + 8), _mm512_add_epi64(_mm512_loadu_si512((const void *)(Ad + 8)),
                                                                   _mm512_add_epi64(_mm512_slli_epi64(h1, 6), l1)));
        }
}
#define PV_RUN_(NQ, DG) for (int db0 = 0; db0 < HD / 16; db0 += (DG)) pv_blk_(NQ, DG, ph, pl, NS, Vb, db0, gl, ng, A)
static void pv_vnni_(int nq, const uint8_t *ph, const uint8_t *pl, int64_t NS, const int8_t *Vb, int64_t NK, int64_t (*A)[HD]) {
    int32_t gl[KCH / 4];
    for (int64_t c0 = 0; c0 < NK; c0 += KCH) {              // int32 sums folded to int64 every KCH keys
        const int64_t c1 = c0 + KCH < NK ? c0 + KCH : NK;
        int64_t ng = 0;
        for (int64_t k = c0; k < c1; k += 4) {              // PV_SKIP: only the 4-key groups with a nonzero P for some
            uint32_t z = !PV_SKIP;                          // query (P = 0 adds exactly 0; ~half the groups in an unzip)
            for (int a = 0; a < nq && !z; a++) {
                uint32_t hq, lq;
                memcpy(&hq, ph + a * NS + k, 4); memcpy(&lq, pl + a * NS + k, 4);
                z = hq | lq;
            }
            if (z) {
                gl[ng++] = (int32_t)k;
#if PV_SKIP
                for (int b = 0; b < 8; b++) __builtin_prefetch(Vb + k * HD + b * 64, 0, 3);   // the group's 512 V bytes
#endif
            }
        }
        switch (nq) {
        case 1: PV_RUN_(1, 4); break;
        case 2: PV_RUN_(2, 4); break;
        case 3: PV_RUN_(3, 2); break;
        case 4: PV_RUN_(4, 2); break;
        case 5: PV_RUN_(5, 1); break;
        case 6: PV_RUN_(6, 1); break;
        case 7: PV_RUN_(7, 1); break;
        default: PV_RUN_(8, 1); break;
        }
    }
}
#undef PV_RUN_
#endif

static inline void aq_row_(const int64_t *o, const int64_t *ev, int64_t sa, uint8_t *A);   // below rqp_
#ifndef ATT_RNG
#define ATT_RNG 1
#endif
// the cache slots queries at positions [pmin, pmax] can see (window w, visible sinks vs): key positions [0, vs) and
// [pmin - w + 1, pmax]; position p sits in slot p, or in a ring (ring > 0: cs sinks + Wr slots) in cs + (p - cs) % Wr
// from p = cs on. Up to 4 slot ranges, rounded out to 16 keys, clipped to NK, sorted and merged; slots outside them hold
// no visible key (P = 0 exactly), so scores, softmax and P.V over the ranges give the same integers. ring < 0 (the
// standalone attend) or ATT_RNG 0: [0, NK).
static int att_ranges_(int64_t pmin, int64_t pmax, int64_t w, int64_t vs, int64_t ring, int64_t cs, int64_t Wr, int64_t NK,
                       int64_t (*rg)[2]) {
    int n = 0;
    int64_t t[6][2];
    if (!ATT_RNG || ring < 0 || (ring > 0 && (vs > cs || Wr <= 0))) { rg[0][0] = 0; rg[0][1] = NK; return 1; }
    if (vs > 0) { t[n][0] = 0; t[n][1] = vs; n++; }         // sink positions (< cs: slot = position)
    int64_t lo = pmin - w + 1;
    if (lo < 0) lo = 0;
    if (lo <= pmax) {
        const int64_t e = ring > 0 ? cs : INT64_MAX;        // positions below e: slot = position
        if (lo < e) { t[n][0] = lo; t[n][1] = (pmax < e ? pmax : e - 1) + 1; n++; }
        if (ring > 0 && pmax >= cs) {
            const int64_t a0 = lo > cs ? lo : cs;
            if (pmax - a0 + 1 >= Wr) { t[n][0] = cs; t[n][1] = cs + Wr; n++; }
            else {
                const int64_t a = cs + (a0 - cs) % Wr, b = cs + (pmax - cs) % Wr;
                if (a <= b) { t[n][0] = a; t[n][1] = b + 1; n++; }
                else { t[n][0] = a; t[n][1] = cs + Wr; n++; t[n][0] = cs; t[n][1] = b + 1; n++; }
            }
        }
    }
    for (int i = 0; i < n; i++) {                           // round out to 16, clip
        t[i][0] &= ~(int64_t)15; t[i][1] = (t[i][1] + 15) & ~(int64_t)15;
        if (t[i][1] > NK) t[i][1] = NK;
    }
    for (int i = 1; i < n; i++)                             // sort by start (n <= 4)
        for (int j = i; j > 0 && t[j][0] < t[j - 1][0]; j--) {
            const int64_t x0 = t[j][0], x1 = t[j][1];
            t[j][0] = t[j - 1][0]; t[j][1] = t[j - 1][1]; t[j - 1][0] = x0; t[j - 1][1] = x1;
        }
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (t[i][0] >= t[i][1]) continue;
        if (m && t[i][0] <= rg[m - 1][1]) { if (t[i][1] > rg[m - 1][1]) rg[m - 1][1] = t[i][1]; }
        else { rg[m][0] = t[i][0]; rg[m][1] = t[i][1]; m++; }
    }
    return m;
}
static void attend_task(const int8_t *q8, const int64_t *SH, const int8_t *K4, const int32_t *KS, const int8_t *V4,
                        const int64_t *kpos, const int64_t *U, const int64_t *idx, const int64_t *rpos,
                        const int64_t *wh, int64_t sinks, int64_t H, int64_t HK, int64_t NS, int64_t NK, int64_t T,
                        int64_t C1, int64_t C2, int64_t C3, int64_t OSH, int64_t *out, int64_t t, int64_t b0, int64_t b1, int32_t *s,
                        uint8_t *ph, uint8_t *pl, uint8_t *Aq, const int64_t *ev, int64_t sa, int64_t ring, int64_t csk,
                        int64_t Wr) {
    const int64_t G = H / HK, u = t / HK, g = t % HK, sl = U[u], w = wh[g];
    const int64_t *kp = kpos + sl * NS;
    const int8_t *Kb = K4 + (sl * HK + g) * NS * HD, *Vb = V4 + (sl * HK + g) * NS * HD;
    const int32_t *ks = KS + (sl * HK + g) * NS;
    const int64_t nqt = T * G;
    int first = 1;
    for (int64_t a0 = b0 * QB; a0 < nqt && a0 < b1 * QB; a0 += QB) {   // query batches [b0, b1) of the task
        int64_t rr[QB], pp[QB], hh[QB], sh[QB], l[QB];
        uint32_t qu[QB][32];
        int nq = 0;
        for (int64_t a = a0; a < nqt && a < a0 + QB; a++) {
            const int64_t r = idx[u * T + a / G];
            if (r < 0) continue;
            rr[nq] = r; pp[nq] = rpos[r]; hh[nq] = g * G + a % G; sh[nq] = SH[r * H + hh[nq]];
            const int8_t *qh = q8 + (r * H + hh[nq]) * HD;
#if defined(KERN_VNNI)
            {                                               // u8 = q + 128 (qu[dg]: bytes 4 dg .. 4 dg + 3)
                const __m512i m80 = _mm512_set1_epi8((char)0x80);
                _mm512_storeu_si512((void *)qu[nq], _mm512_xor_si512(_mm512_loadu_si512((const void *)qh), m80));
                _mm512_storeu_si512((void *)(qu[nq] + 16), _mm512_xor_si512(_mm512_loadu_si512((const void *)(qh + 64)), m80));
            }
            if (0)
#endif
            for (int dg = 0; dg < 32; dg++) {
                uint32_t v = 0;
                for (int b = 0; b < 4; b++) {
#if defined(KERN_SDOT)
                    v |= (uint32_t)(uint8_t)qh[4 * dg + b] << (8 * b);           // s8 as is
#else
                    v |= (uint32_t)(uint8_t)(qh[4 * dg + b] + 128) << (8 * b);   // u8 = q + 128
#endif
                }
                qu[nq][dg] = v;
            }
            nq++;
        }
        if (!nq) continue;
        int64_t pmin = pp[0], pmax = pp[0];
        for (int a = 1; a < nq; a++) { pmin = pp[a] < pmin ? pp[a] : pmin; pmax = pp[a] > pmax ? pp[a] : pmax; }
        int64_t rg[4][2];
        const int nr = att_ranges_(pmin, pmax, w, sinks, ring, csk, Wr, NK, rg);
#if ATASK_PF
        // an unzip task is short (~185 keys, ~3 queries): its K and V come from DRAM one latency at a time unless every
        // line is requested up front (K: 32 planes of the ranges' keys x 4 bytes; V: keys x 128 bytes contiguous)
        if (first)
            for (int ri = 0; ri < nr; ri++) {
                const int64_t r0 = rg[ri][0], rn = rg[ri][1] - rg[ri][0];
                for (int64_t b = 0; b < rn * 128; b += 64) __builtin_prefetch(Kb + KIX(0, r0) + b, 0, 3);
                for (int64_t b = 0; b < rn * 4; b += 64) __builtin_prefetch((const char *)(ks + r0) + b, 0, 3);
                for (int64_t b = 0; b < rn * 8; b += 64) __builtin_prefetch((const char *)(kp + r0) + b, 0, 3);
#if !PV_SKIP
                for (int64_t b = 0; b < rn * HD; b += 64) __builtin_prefetch(Vb + r0 * HD + b, 0, 2);
#endif
            }
#endif
        first = 0;
        // scores s[a][k] for the keys of the ranges (visibility in the softmax pass)
#if defined(KERN_VNNI)
        for (int ri = 0; ri < nr; ri++)
            sc_vnni_(nq, qu, Kb + KIX(0, rg[ri][0]), ks + rg[ri][0], NS, rg[ri][1] - rg[ri][0], s + rg[ri][0]);
#else
        for (int ri = 0; ri < nr; ri++)
        for (int64_t k0 = rg[ri][0]; k0 < rg[ri][1]; k0 += 16) {
#if defined(KERN_SDOT)
            for (int a = 0; a < nq; a++) {
                int32x4_t a0_ = vdupq_n_s32(0), a1_ = a0_, a2_ = a0_, a3_ = a0_;
                for (int dg = 0; dg < 32; dg++) {
                    const int8_t *kb = Kb + KIX(dg, k0);
                    const int8x16_t qv = vreinterpretq_s8_u32(vdupq_n_u32(qu[a][dg]));
                    a0_ = vdotq_s32(a0_, qv, vld1q_s8(kb)); a1_ = vdotq_s32(a1_, qv, vld1q_s8(kb + 16));
                    a2_ = vdotq_s32(a2_, qv, vld1q_s8(kb + 32)); a3_ = vdotq_s32(a3_, qv, vld1q_s8(kb + 48));
                }
                int32_t *sa = s + a * NS + k0;
                vst1q_s32(sa, a0_); vst1q_s32(sa + 4, a1_); vst1q_s32(sa + 8, a2_); vst1q_s32(sa + 12, a3_);
            }
            (void)ks;
#else
            for (int a = 0; a < nq; a++)
                for (int kk = 0; kk < 16; kk++) {
                    int32_t acc = 0;
                    for (int dg = 0; dg < 32; dg++)
                        for (int b = 0; b < 4; b++)
                            acc += (int32_t)(uint8_t)(qu[a][dg] >> (8 * b)) * (int32_t)Kb[KIX(dg, k0 + kk) + b];
                    s[a * NS + k0 + kk] = acc - 128 * ks[k0 + kk];
                }
#endif
        }
#endif
        // the int-v3 softmax -> P = 64 ph + pl (u8 halves) and l = max(1, sum P)
        for (int a = 0; a < nq; a++) {
            int64_t L = softmax_row_(s + a * NS, kp, (const int64_t (*)[2])rg, nr, pp[a], w, sinks, sh[a], C1, C2, C3, ph + a * NS, pl + a * NS);
            l[a] = L < 1 ? 1 : L;
        }
#if defined(KERN_VNNI)
        {
            int64_t A[QB][HD];
            memset(A, 0, sizeof(int64_t) * HD * nq);
            for (int ri = 0; ri < nr; ri++)
                pv_vnni_(nq, ph + rg[ri][0], pl + rg[ri][0], NS, Vb + rg[ri][0] * HD, rg[ri][1] - rg[ri][0], A);
            for (int a = 0; a < nq; a++) {
                int64_t *o = out + rr[a] * H * HD + hh[a] * HD;
                const int64_t la = l[a];
                if (la <= ((int64_t)1 << 26) && OSH <= 16) {
                    // |A| <= 127 l (P >= 0, |V| <= 127), so num < 2^49 is exact as a double and the quotient < 2^24:
                    // num * (1 / l) is within one of floor(num / l), fixed both ways by one multiply
                    const double rl = 1.0 / (double)la;
#pragma omp simd
                    for (int i = 0; i < HD; i++) {
                        const int64_t X = (int64_t)((uint64_t)A[a][i] << OSH);
                        const int64_t ab = X < 0 ? -X : X, num = ab + (la >> 1);
                        int64_t v = (int64_t)((double)num * rl);
                        const int64_t r = num - v * la;
                        v += (r >= la) - (r < 0);
                        o[i] = X < 0 ? -v : (X > 0 ? v : 0);
                    }
                } else {
                    for (int i = 0; i < HD; i++) {
                        const int64_t X = (int64_t)((uint64_t)A[a][i] << OSH);
                        const int64_t ab = X < 0 ? -X : X;
                        const int64_t v = (ab + (la >> 1)) / la;
                        o[i] = X < 0 ? -v : (X > 0 ? v : 0);
                    }
                }
            }
        }
#else
        // P . V per 16-wide block of d: int32 sums of the halves, folded to int64 every KCH keys
        for (int db = 0; db < HD / 16; db++) {
            int64_t A[QB][16];
            memset(A, 0, sizeof(A));
            for (int ri = 0; ri < nr; ri++)
            for (int64_t c0 = rg[ri][0]; c0 < rg[ri][1]; c0 += KCH) {
                const int64_t c1 = c0 + KCH < rg[ri][1] ? c0 + KCH : rg[ri][1];
#if defined(KERN_SDOT)
                for (int a = 0; a < nq; a++) {
                    int32x4_t h0 = vdupq_n_s32(0), h1 = h0, h2 = h0, h3 = h0, l0 = h0, l1 = h0, l2 = h0, l3 = h0;
                    for (int64_t k = c0; k < c1; k += 4) {
                        const int8_t *vb = Vb + (k / 4 * HD + db * 16) * 4;
                        uint32_t hq, lq;
                        memcpy(&hq, ph + a * NS + k, 4); memcpy(&lq, pl + a * NS + k, 4);
                        const int8x16_t hv = vreinterpretq_s8_u32(vdupq_n_u32(hq)), lv = vreinterpretq_s8_u32(vdupq_n_u32(lq));
                        const int8x16_t v0 = vld1q_s8(vb), v1 = vld1q_s8(vb + 16), v2 = vld1q_s8(vb + 32), v3 = vld1q_s8(vb + 48);
                        h0 = vdotq_s32(h0, hv, v0); h1 = vdotq_s32(h1, hv, v1); h2 = vdotq_s32(h2, hv, v2); h3 = vdotq_s32(h3, hv, v3);
                        l0 = vdotq_s32(l0, lv, v0); l1 = vdotq_s32(l1, lv, v1); l2 = vdotq_s32(l2, lv, v2); l3 = vdotq_s32(l3, lv, v3);
                    }
                    int32_t h_[16], l_[16];
                    vst1q_s32(h_, h0); vst1q_s32(h_ + 4, h1); vst1q_s32(h_ + 8, h2); vst1q_s32(h_ + 12, h3);
                    vst1q_s32(l_, l0); vst1q_s32(l_ + 4, l1); vst1q_s32(l_ + 8, l2); vst1q_s32(l_ + 12, l3);
                    for (int i = 0; i < 16; i++) A[a][i] += 64 * (int64_t)h_[i] + l_[i];
                }
#else
                for (int a = 0; a < nq; a++)
                    for (int i = 0; i < 16; i++) {
                        int64_t acc = 0;
                        for (int64_t k = c0; k < c1; k++)
                            acc += (int64_t)(64 * ph[a * NS + k] + pl[a * NS + k]) * Vb[(k / 4 * HD + db * 16 + i) * 4 + k % 4];
                        A[a][i] += acc;
                    }
#endif
            }
            for (int a = 0; a < nq; a++) {
                int64_t *o = out + rr[a] * H * HD + hh[a] * HD + db * 16;
                const int64_t la = l[a];
                if (la <= ((int64_t)1 << 26) && OSH <= 16) {
                    // |A| <= 127 l (P >= 0, |V| <= 127), so num < 2^49: exact as a double; the rounded quotient is
                    // floor(num / l) or one above it, fixed by one multiply (vectorised; the int64 divide was most of an
                    // unzip task's time)
                    const double ld = (double)la;
#pragma omp simd
                    for (int i = 0; i < 16; i++) {
                        const int64_t X = (int64_t)((uint64_t)A[a][i] << OSH);
                        const int64_t ab = X < 0 ? -X : X, num = ab + (la >> 1);
                        int64_t v = (int64_t)((double)num / ld);
                        v -= v * la > num;
                        o[i] = X < 0 ? -v : (X > 0 ? v : 0);
                    }
                } else {
                    for (int i = 0; i < 16; i++) {
                        const int64_t X = (int64_t)((uint64_t)A[a][i] << OSH);
                        const int64_t ab = X < 0 ? -X : X;
                        const int64_t v = (ab + (la >> 1)) / la;
                        o[i] = X < 0 ? -v : (X > 0 ? v : 0);
                    }
                }
            }
        }
#endif
        if (Aq)                                             // layer_post's A quant of these outputs, fused (step_native)
            for (int a = 0; a < nq; a++) aq_row_(out + (rr[a] * H + hh[a]) * HD, ev + hh[a] * HD, sa, Aq + (rr[a] * H + hh[a]) * HD);
    }
}

// out [R, H * 128] int64: the rows idx [u, T] (-1: padding) of slots U [u]; rows not in idx are not written.
// Returns 0, or -1 when a scratch allocation failed.
struct hc_s;                                                // heads+cache of one attention task's rows (HCF), below
static void hc_task_(const struct hc_s *c, int64_t t, int64_t HK, int64_t H, int64_t T, const int64_t *idx);
// query-batch pieces per attention task (attend_b): split when there are few tasks for the team
static int64_t att_nsub_(int64_t T, int64_t H, int64_t HK, int64_t nu, int64_t nt) {
    const int64_t nbt = (T * (H / HK) + QB - 1) / QB, ntk = nu * HK;
    int64_t nsub = ntk >= ASPLIT * nt || nbt <= 1 ? 1 : (ASPLIT * nt + ntk - 1) / ntk;
    return nsub > nbt ? nbt : nsub;
}
static void attend_b(kt_t *kt, const int8_t *q8, const int64_t *SH, const int8_t *K4, const int32_t *KS, const int8_t *V4,
                     const int64_t *kpos, const int64_t *U, const int64_t *idx, const int64_t *rpos, const int64_t *wh,
                     int64_t sinks, int64_t H, int64_t HK, int64_t NS, int64_t NK, int64_t T, int64_t nu, int64_t C1,
                     int64_t C2, int64_t C3, int64_t OSH, int64_t *out, int32_t *s, uint8_t *ph, uint8_t *pl, int ok,
                     uint8_t *Aq, const int64_t *ev, int64_t sa, int64_t ring, int64_t csk, int64_t Wr, const struct hc_s *hc) {
    // few tasks for the team (zip: <= 16 slots x 8 kv heads, up to 32 query batches each): split each task's query
    // batches into nsub pieces (a piece writes only its own queries' outputs). hc (only with nsub 1): each task first
    // computes its rows' heads and writes their keys / values (layer_pre_b's heads+cache phase, skipped)
    const int64_t nbt = (T * (H / HK) + QB - 1) / QB, ntk = nu * HK;
    const int64_t nsub = att_nsub_(T, H, HK, nu, kt->nt);
    const int64_t ACH = ntk * nsub >= 16 * kt->nt ? 4 : 2;  // tasks per dynamic chunk: 4 with many a thread (1 MB unzip,
                                                            // 16 threads: attention -8%), else 2 for balance
    if (knuma_n0 > 0 && knuma_n0 < kt->nt && nu <= 4096) {  // two nodes: tasks of own-node slots first
        int16_t lu[2][4096];                                // U indices of first- / second-node slots
        int64_t nl[2] = {0, 0};
        for (int64_t u = 0; u < nu; u++) { const int b = U[u] >= knuma_sb; lu[b][nl[b]++] = (int16_t)u; }
        const int64_t j = kdyn_(kt), me = kt->it >= knuma_n0;
        for (int pass = 0; pass < 2; pass++) {
            const int64_t nd = pass ? 1 - me : me, hi = nl[nd] * HK;
            int64_t *q = nd ? &kt->sh->qn1[j] : &kt->sh->qn0[j];
            for (int64_t k0 = __atomic_fetch_add(q, ACH, __ATOMIC_RELAXED); k0 < hi * nsub; k0 = __atomic_fetch_add(q, ACH, __ATOMIC_RELAXED))
                for (int64_t ku = k0; ku < k0 + ACH && ku < hi * nsub; ku++) {
                    const int64_t k = ku / nsub, su = ku % nsub;
                    if (hc) hc_task_(hc, lu[nd][k / HK] * HK + k % HK, HK, H, T, idx);
                    if (ok)
                        attend_task(q8, SH, K4, KS, V4, kpos, U, idx, rpos, wh, sinks, H, HK, NS, NK, T, C1, C2, C3, OSH, out,
                                    lu[nd][k / HK] * HK + k % HK, su * nbt / nsub, (su + 1) * nbt / nsub, s, ph, pl, Aq, ev, sa, ring, csk, Wr);
                }
        }
    } else {
        KDFOR(tu, nu * HK * nsub, ACH) {
            if (hc) hc_task_(hc, tu / nsub, HK, H, T, idx);
            if (ok)
                attend_task(q8, SH, K4, KS, V4, kpos, U, idx, rpos, wh, sinks, H, HK, NS, NK, T, C1, C2, C3, OSH, out, tu / nsub,
                            tu % nsub * nbt / nsub, (tu % nsub + 1) * nbt / nsub, s, ph, pl, Aq, ev, sa, ring, csk, Wr);
        }
    }
    kbar_(kt);
}

int attend(const int8_t *q8, const int64_t *SH, const int8_t *K4, const int32_t *KS, const int8_t *V4,
           const int64_t *kpos, const int64_t *U, const int64_t *idx, const int64_t *rpos, const int64_t *wh,
           int64_t sinks, int64_t H, int64_t HK, int64_t NS, int64_t NK, int64_t T, int64_t nu, int64_t C1,
           int64_t C2, int64_t C3, int64_t OSH, int64_t *out, int64_t nthreads) {
    int64_t err = 0;
    {
        KTEAM(nthreads) {
            int32_t *s = malloc(sizeof(int32_t) * QB * NS);
            uint8_t *ph = malloc(QB * NS), *pl = malloc(QB * NS);
            const int ok = s && ph && pl;
            if (!ok) kerr_(kt);
            attend_b(kt, q8, SH, K4, KS, V4, kpos, U, idx, rpos, wh, sinks, H, HK, NS, NK, T, nu, C1, C2, C3, OSH, out,
                     s, ph, pl, ok, NULL, NULL, 0, -1, 0, 0, NULL);
            free(s); free(ph); free(pl);
        }
        err = ksh_.err;
    }
    return err ? -1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// head: the int-v3 head CDF (cpu_fused.head_tf / head_math's integers) without [n, Vc] int64 intermediates.
//   X8 [n, 1024] int8 rows; Wp [VP / 32, 256, 32, 4] int8 (per 32-column block: 4 consecutive k of each column; VP = Vc
//   padded to 32, zero columns), Wcs [VP] int32
//   sum_k W[k][j]; mv [Vc] int64; hr, sh [n] int64; exp_cdf [17408] int64; lg [n, VP] int32 scratch.
//   mode 1: key [n] = packed column s -> out (s, cdf(s), cdf(s + 1)); mode 0: key = b* -> s with cdf(s) <= b* < cdf(s + 1)
//   dd, Lm [n]: the n-gram mixture's draft column (-1 none) and weight.
// Pass 1 (columns split over threads): 8-row x 32-column int32 GEMM tiles, the logits requant(t mv hr, sh) clamped to
// +-2^30 into lg and each thread's row maxima. Pass 2 (rows over threads): w = exp_cdf[min(M - lg, 17407)], the sums.
#define HB 256
static inline int64_t requant_(int64_t x, int64_t s) {
    if (s >= 0) return (x + ((((int64_t)1) << s) >> 1)) >> s;
    return (int64_t)((uint64_t)x << (-s));
}
static inline int64_t bitlen_(int64_t x) {
    int64_t b = 0;
    for (int i = 0; i < 63; i++) if (x >= ((int64_t)1 << i)) b++;
    return b;
}
static inline int64_t fdiv_(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
    return q;
}
typedef struct { int64_t k, Cs, Bq, Lm, Rm, dd; } qctx;
static inline int64_t q_(const qctx *c, int64_t Pm1, int64_t j) {
    if (j <= 0) return 0;
    const int64_t A = fdiv_((Pm1 >> c->k) * c->Bq, c->Cs);
    return A - ((A * c->Lm) >> 16) + 2 * j + (j > c->dd ? c->Rm : 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// layers: cpu_fused.pre_a / pre_q / pre_k (layer_pre) and post (layer_post) of a layer with static norm sites 1 and 2,
// a static attention-output site and block-scaled down rows (dblock), in one OpenMP region each. GEMMs: 8-row x 32-column
// int32 tiles over packed weights [N / 32, K / 4, 32, 4] with per-128-k column sums (the u8 offset's correction) and the
// integer epilogues fused in. Rows are offset (x + XOFF) in the GEMM inputs.
#include <math.h>
#if defined(KERN_SDOT)
#define XOFF 0
#else
#define XOFF 128
#endif
#define SATV (((int64_t)1 << 31) - 1)
#ifndef EPRES
#define EPRES 1                                             // o / down residual epilogues in AVX-512 (gcc left them scalar)
#endif
// GEMM task order: thread i owns column blocks [i NCB / T, (i + 1) NCB / T) (its weights stay in its L2) and walks the
// row blocks in chunks of RCB (the chunk's activations stay in L2 across its column blocks); then KBAR.
#ifndef RCB
#define RCB 16
#endif
#ifndef PF_ALL
#define PF_ALL 0                                            // 1: every row-block tile prefetches (else the last only)
#endif
#ifndef PFD
#define PFD 1                                               // column blocks ahead to prefetch
#endif
#ifndef RBS
#if defined(KERN_VNNI) && !VNNI_ASM
#define RBS 7                                               // rows per row block at most (VNNI intrinsics: gcc spilled 8-row
#else                                                       // tiles' accumulators, 12-20% slower a row; the asm tiles do not)
#define RBS 8
#endif
#endif
#ifndef RB_BAL
#define RB_BAL 1                                            // rows split evenly over the ceil(R / 8) row blocks
#endif
#if RB_BAL                                                  // (41 rows: 7 x 5 + 6, not 8 x 5 + 1: a tile of < 5 rows is
#define RB0_(rb, nrb, R) ((rb) * (R) / (nrb))               // bound by the dot-product latency, nearly a full tile's time)
#else
#define RB0_(rb, nrb, R) ((rb) * RBS < (R) ? (rb) * RBS : (R))
#endif
#ifndef PF_SPREAD
#define PF_SPREAD 1                                         // the next block's prefetch shared by all row-block tiles
#endif
#if PF_SPREAD
#define PFT_(rb, nrb) 1
#define PFI_(rb) ((int)((rb) % RCB))
#define PFN_(rb, nrb) ((int)((nrb) - (rb) / RCB * RCB < RCB ? (nrb) - (rb) / RCB * RCB : RCB))
#else
#define PFT_(rb, nrb) (PF_ALL || (rb) == (nrb) - 1 || (rb) % RCB == RCB - 1)
#define PFI_(rb) 0
#define PFN_(rb, nrb) 1
#endif
static inline void kmap_(int64_t ki, int64_t c0, int64_t ncl, int64_t nrb, int64_t *cb, int64_t *rb) {
    const int64_t c = ki / (ncl * RCB), off = ki - c * ncl * RCB, rl = nrb - c * RCB < RCB ? nrb - c * RCB : RCB;
    *cb = c0 + off / rl;
    *rb = c * RCB + off % rl;
}
#if !defined(KERN_DYN) && defined(__APPLE__)
#define KERN_DYN 1                                          // cores of two speeds (Apple): tasks handed out as threads free
#endif
#if KERN_DYN
#ifndef KDYN_DIV
#define KDYN_DIV 4                                          // dynamic chunks: about 1 / (KDYN_DIV T) of the tasks
#endif
#define KLOOP(NCB, NRB, CB, RB)                                                                                         \
    KDFOR(kti_, (NCB) * (NRB), (NRB) < 4 ? ((NCB) * (NRB) + kt->nt - 1) / kt->nt                                        \
                 : ((NCB) * (NRB) / (KDYN_DIV * kt->nt) > 1 ? (NCB) * (NRB) / (KDYN_DIV * kt->nt) : 1))                  \
        for (int64_t CB = kti_ / (NRB), RB = kti_ % (NRB), kd_ = 0; kd_ < 1; kd_++)
#else
// static. Many column blocks a thread (>= KSPLIT2D_MUL): thread t takes column blocks [t NCB / nt, (t + 1) NCB / nt) and
// every row block, rows in chunks of RCB (kmap_); fewer (qkv at 88 threads; o / down: 32 column blocks): the NCB x NRB
// tiles in column-major order, thread t taking tiles [t T / nt, (t + 1) T / nt), balanced to one tile (1 MB x1_code, 88
// threads: zip -19%, unzip -13%; 16 threads: the column split, 6% faster zip)
#ifndef KSPLIT2D_MUL
#define KSPLIT2D_MUL 2
#endif
#ifndef KGRID
#define KGRID 1
#endif
#ifndef KGRID_MINR
#define KGRID_MINR 64                                        // row blocks from which the grid split may be used (zip)
#endif
#if KGRID
// thread kt->it's tiles: column blocks [c0, c0 + cl) x row blocks [r0, r0 + rl). Many column blocks (>= KSPLIT2D_MUL a
// thread): a column range, every row; else a gc x gr grid of rectangles (gr = nt / gc), gc the one with the fewest tiles
// on the busiest thread, then the fewest bytes it reads (32 K per column block, RBS K per row block): each thread
// reuses its rows across its columns and its weights across its rows (the column-major tile ranges did neither)
static inline int64_t kgrid_(const kt_t *kt, int64_t N, int64_t R, int64_t *c0, int64_t *cl, int64_t *r0, int64_t *rl,
                             int64_t *cm_, int64_t *ke) {
    const int64_t nt = kt->nt, t = kt->it;
    *cm_ = 0;
    if (N >= KSPLIT2D_MUL * nt) {
        *c0 = t * N / nt; *cl = (t + 1) * N / nt - *c0; *r0 = 0; *rl = R; *ke = *cl * *rl;
        return 0;
    }
    int64_t bg = 1, bT = INT64_MAX, bD = INT64_MAX;
    for (int64_t gc = 1; gc <= nt && gc <= N; gc++) {
        int64_t gr = nt / gc; if (gr > R) gr = R;
        const int64_t cm = (N + gc - 1) / gc, rm = (R + gr - 1) / gr, T = cm * rm, D = cm * 32 + rm * RBS;
        if (T < bT || (T == bT && D < bD)) { bT = T; bD = D; bg = gc; }
    }
    const int64_t To = (N * R + nt - 1) / nt, Do = (To / R + 2) * 32 + (To < R ? To : R) * RBS;   // column-major ranges
    if (R < KGRID_MINR || !(10 * bT <= 11 * To && bD < Do)) {   // few rows (unzip: X fits in L2): the weights dominate,
                                                                // read each about once (column-major ranges)
        *cm_ = 1; *ke = (t + 1) * N * R / nt;
        return t * N * R / nt;
    }
    int64_t gr = nt / bg; if (gr > R) gr = R;
    if (t >= bg * gr) { *c0 = *cl = *r0 = *rl = 0; *ke = 0; return 0; }
    const int64_t cg = t % bg, rg = t / bg;
    *c0 = cg * N / bg; *cl = (cg + 1) * N / bg - *c0; *r0 = rg * R / gr; *rl = (rg + 1) * R / gr - *r0;
    *ke = *cl * *rl;
    return 0;
}
static inline void kmap2_(int64_t ki, int64_t c0, int64_t ncl, int64_t r0, int64_t nrl, int64_t *cb, int64_t *rb) {
    const int64_t c = ki / (ncl * RCB), off = ki - c * ncl * RCB, rl = nrl - c * RCB < RCB ? nrl - c * RCB : RCB;
    *cb = c0 + off / rl;
    *rb = r0 + c * RCB + off % rl;
}
#define KLOOP(NCB, NRB, CB, RB)                                                                                         \
    for (int64_t kN_ = (NCB), kR_ = (NRB), kc0_ = 0, kcl_ = 0, kr0_ = 0, krl_ = 0, kcm_ = 0, ke_ = 0,                 \
                 ki_ = kgrid_(kt, kN_, kR_, &kc0_, &kcl_, &kr0_, &krl_, &kcm_, &ke_), CB = 0, RB = 0;                   \
         ki_ < ke_ && (kcm_ ? (CB = ki_ / kR_, RB = ki_ % kR_) : (kmap2_(ki_, kc0_, kcl_, kr0_, krl_, &CB, &RB), 0), 1); ki_++)
#else
#define KLOOP(NCB, NRB, CB, RB)                                                                                         \
    for (int64_t kN_ = (NCB), kR_ = (NRB), k2d_ = kN_ < KSPLIT2D_MUL * kt->nt,                                         \
                 kc0_ = k2d_ ? 0 : kt->it * kN_ / kt->nt, kcl_ = k2d_ ? 0 : (kt->it + 1) * kN_ / kt->nt - kc0_,       \
                 ki_ = k2d_ ? kt->it * kN_ * kR_ / kt->nt : 0, ke_ = k2d_ ? (kt->it + 1) * kN_ * kR_ / kt->nt : kcl_ * kR_, \
                 CB = 0, RB = 0;                                                                                        \
         ki_ < ke_ && (k2d_ ? (CB = ki_ / kR_, RB = ki_ % kR_) : (kmap_(ki_, kc0_, kcl_, kR_, &CB, &RB), 0), 1); ki_++)
#endif
#endif

#ifdef KERN_PROF                                            // phase timers of layer_pre / layer_post (research builds;
double omp_get_wtime(void);                                 // no omp.h: Apple clang + torch's libomp)
double kprof[32], kpw[32], katt[64];                       // kpw: mean seconds a thread waited in barriers, per phase;
static double kp_t, kp_w, kprof_last_;                      // katt: attention seconds per layer
#define KPROF(i) kbar_(kt); if (kt->it == 0) { const double t_ = omp_get_wtime(); double w_ = 0;                         \
    for (int j_ = 0; j_ < kt->nt; j_++) w_ += kwt_[j_ * 8];                                                        \
    w_ /= kt->nt; kprof_last_ = t_ - kp_t; if (i) { kprof[i] += t_ - kp_t; kpw[i] += w_ - kp_w; } kp_t = t_; kp_w = w_; }
#else
#define KPROF(i)
#endif

typedef struct {
    const int64_t *G1; int64_t mN1, shN1;
    const int8_t *Wqkv; const int32_t *CSqkv; const int64_t *mqkv, *shqkv;
    const int64_t *Gq, *Gk; int64_t mq, shq, mk, shk, SHp;
    const int64_t *ev; int64_t sa;
    const int8_t *Wo; const int32_t *CSo; const int64_t *mo, *sho;
    const int64_t *G2; int64_t mN2, shN2;
    const int8_t *Wgu; const int32_t *CSgu; const int64_t *mgu, *shgu;
    const int8_t *Wd; const int32_t *CSd; const int64_t *md, *shd;
    int64_t H, hk, dm, dff, decap;
    int64_t s1, s2, sd, sdv, dblock;                        // static norm 1 / 2 (else dynamic norm8), static site d (step
    int64_t gu32; const int32_t *mgu32; const int64_t *sigp; // gu32: g, u fit 30 bits (Native checks): int32 epilogue
} layer_t;                                                  // sdv), down blocks of dblock (128) or 0 (one site d GEMM)

static inline int64_t shl_(int64_t x, int64_t k) { return (int64_t)((uint64_t)x << k); }
static inline int64_t rq_(int64_t x, int64_t s) {          // requant: round half up right shift, or left shift
    if (s >= 0) return (x + ((((int64_t)1) << s) >> 1)) >> s;
    return shl_(x, -s);
}
static inline int64_t clamp_(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline int64_t rqp_(int64_t x, int64_t s) { return (x + ((((int64_t)1) << s) >> 1)) >> s; }   // rq_, s >= 0
// A = clamp(rqp_(o << ev, sa), +-127) + XOFF over a head's HD values (layer_post_b's A quant, fused into attention)
static inline void aq_row_(const int64_t *o, const int64_t *ev, int64_t sa, uint8_t *A) {
#pragma omp simd
    for (int64_t i = 0; i < HD; i++) {
        const int64_t v = rqp_(shl_(o[i], ev[i]), sa);
        A[i] = (uint8_t)((v < -127 ? -127 : (v > 127 ? 127 : v)) + XOFF);
    }
}
static inline int64_t rqg_(int64_t x, int64_t s) {         // rq_ without branches: ((x + half) >> right) << left
    const int64_t r = s > 0 ? s : 0, l = s < 0 ? -s : 0;
    return (int64_t)((uint64_t)((x + ((((int64_t)1) << r) >> 1)) >> r) << l);
}

#if KERN_VNNI                                               // AVX-512 epilogues (gcc leaves these loops scalar)
static inline __m512i rqv_(__m512i x, __m512i s) {          // rqp_ on 8 int64 lanes (s >= 0)
    const __m512i half = _mm512_srli_epi64(_mm512_sllv_epi64(_mm512_set1_epi64(1), s), 1);
    return _mm512_srav_epi64(_mm512_add_epi64(x, half), s);
}
static inline void ep_q32_(const int32_t *t, const int64_t *m, const int64_t *s, int32_t *y) {   // y = (int32) rqp_(t m, s), 32
    for (int k = 0; k < 32; k += 8) {
        const __m512i v = _mm512_mullo_epi64(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(t + k))),
                                             _mm512_loadu_si512((const void *)(m + k)));
        _mm256_storeu_si256((__m256i *)(y + k), _mm512_cvtepi64_epi32(rqv_(v, _mm512_loadu_si512((const void *)(s + k)))));
    }
}
// y = clamp(x + rqp_(t m, s), +-SATV) over 32 lanes, t int32 (o GEMM) or int64 (down, blocks): the residual epilogues
static inline void ep_res32_(const int32_t *t, const int64_t *m, const int64_t *s, const int64_t *x, int64_t *y) {
    const __m512i lo = _mm512_set1_epi64(-SATV), hi = _mm512_set1_epi64(SATV);
    for (int k = 0; k < 32; k += 8) {
        const __m512i v = _mm512_mullo_epi64(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(t + k))),
                                             _mm512_loadu_si512((const void *)(m + k)));
        const __m512i r = _mm512_add_epi64(_mm512_loadu_si512((const void *)(x + k)), rqv_(v, _mm512_loadu_si512((const void *)(s + k))));
        _mm512_storeu_si512((void *)(y + k), _mm512_min_epi64(_mm512_max_epi64(r, lo), hi));
    }
}
static inline void ep_res64_(const int64_t *t, const int64_t *m, const int64_t *s, const int64_t *x, int64_t *y) {
    const __m512i lo = _mm512_set1_epi64(-SATV), hi = _mm512_set1_epi64(SATV);
    for (int k = 0; k < 32; k += 8) {
        const __m512i v = _mm512_mullo_epi64(_mm512_loadu_si512((const void *)(t + k)), _mm512_loadu_si512((const void *)(m + k)));
        const __m512i r = _mm512_add_epi64(_mm512_loadu_si512((const void *)(x + k)), rqv_(v, _mm512_loadu_si512((const void *)(s + k))));
        _mm512_storeu_si512((void *)(y + k), _mm512_min_epi64(_mm512_max_epi64(r, lo), hi));
    }
}
static inline void q8_rq_(const int64_t *o, int64_t e, int8_t *q, int n) {     // q = clamp(rqp_(o, e), +-127), n % 8 == 0
    const __m512i half = _mm512_set1_epi64((((int64_t)1) << e) >> 1), lo = _mm512_set1_epi64(-127), hi = _mm512_set1_epi64(127);
    const __m128i sc = _mm_cvtsi64_si128(e);
    for (int k = 0; k < n; k += 8) {
        __m512i v = _mm512_sra_epi64(_mm512_add_epi64(_mm512_loadu_si512((const void *)(o + k)), half), sc);
        v = _mm512_min_epi64(_mm512_max_epi64(v, lo), hi);
        _mm_storel_epi64((__m128i *)(q + k), _mm512_cvtepi64_epi8(v));
    }
}
static inline void d8_rq_(const int32_t *h, int64_t e, uint8_t *q, int n) {    // q = clamp(rqp_(h, e), +-127) + XOFF, |h| < 2^30
    const __m512i half = _mm512_set1_epi32((int32_t)((((int64_t)1) << e) >> 1)), lo = _mm512_set1_epi32(-127),
                  hi = _mm512_set1_epi32(127), off = _mm512_set1_epi32(XOFF);
    const __m128i sc = _mm_cvtsi64_si128(e);
    for (int k = 0; k < n; k += 16) {
        __m512i v = _mm512_sra_epi32(_mm512_add_epi32(_mm512_loadu_si512((const void *)(h + k)), half), sc);
        v = _mm512_add_epi32(_mm512_min_epi32(_mm512_max_epi32(v, lo), hi), off);
        _mm_storeu_si128((__m128i *)(q + k), _mm512_cvtepi32_epi8(v));
    }
}
// gu32 epilogue of 32 columns: h = clamp(silu_mul(rqp_(tg mg, sg), rqp_(tu mu, su)), +-cap) (cpu_fused.silu_mul)
static inline void ep_gu_(const int32_t *tg, const int32_t *tu, const int64_t *mg, const int64_t *sg, const int64_t *mu,
                          const int64_t *su, const int64_t *sp, int64_t cap, int32_t *h) {
    const __m512i c1024 = _mm512_set1_epi64(1024), c63 = _mm512_set1_epi64(63), c32 = _mm512_set1_epi64(32),
                  c65536 = _mm512_set1_epi64(65536), r15 = _mm512_set1_epi64(1 << 15), r11 = _mm512_set1_epi64(1 << 11),
                  vcap = _mm512_set1_epi64(cap), ncap = _mm512_set1_epi64(-cap), z = _mm512_setzero_si512();
    for (int k = 0; k < 32; k += 8) {
        const __m512i g = rqv_(_mm512_mullo_epi64(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(tg + k))),
                                                  _mm512_loadu_si512((const void *)(mg + k))), _mm512_loadu_si512((const void *)(sg + k)));
        const __m512i u = rqv_(_mm512_mullo_epi64(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(tu + k))),
                                                  _mm512_loadu_si512((const void *)(mu + k))), _mm512_loadu_si512((const void *)(su + k)));
        const __m512i a = _mm512_abs_epi64(g);
        const __m512i idx = _mm512_min_epi64(_mm512_srai_epi64(a, 6), c1024);
        const __m512i fr = _mm512_mask_blend_epi64(_mm512_cmpge_epi64_mask(idx, c1024), _mm512_and_si512(a, c63), z);
        const __m512i pr = _mm512_i64gather_epi64(idx, (const void *)sp, 8);
        const __m512i s0 = _mm512_srai_epi64(_mm512_slli_epi64(pr, 32), 32), d = _mm512_srai_epi64(pr, 32);
        __m512i sgm = _mm512_add_epi64(s0, _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(d, fr), c32), 6));
        sgm = _mm512_mask_blend_epi64(_mm512_cmplt_epi64_mask(g, z), sgm, _mm512_sub_epi64(c65536, sgm));
        const __m512i t1 = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(g, sgm), r15), 16);
        __m512i hv = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(t1, u), r11), 12);
        hv = _mm512_min_epi64(_mm512_max_epi64(hv, ncap), vcap);
        _mm256_storeu_si256((__m256i *)(h + k), _mm512_cvtepi64_epi32(hv));
    }
}
#endif
static inline int64_t blen_(int64_t x) { return x <= 0 ? 0 : 64 - __builtin_clzll((uint64_t)x); }
static inline int64_t isqrt_(int64_t n) {
    if (n <= 0) return 0;
    int64_t s = (int64_t)sqrt((double)n);
    while (s > 0 && s * s > n) s--;
    while ((s + 1) * (s + 1) <= n) s++;
    return s;
}

// int32 tile t[nr][32] = X[rows] . W[:, 32-column block] over k groups [g0, g1) (X offset by XOFF, corrected by cs)
#if defined(KERN_VNNI)
static inline __attribute__((always_inline)) void tile_vnni(const uint8_t *X, int64_t ldx, const int NR, const int8_t *Wb,
                                                            int64_t g0, int64_t g1, const int32_t *cs, int32_t t[8][32],
                                                            const int8_t *pf, int pi, int pn) {
    __m512i a0[8], a1[8];                                   // NR is a constant at each call: registers, no spills
    int pc = pi;                                            // prefetch the g = pi (mod pn) lines of pf only
#pragma GCC unroll 8
    for (int r = 0; r < NR; r++) a0[r] = a1[r] = _mm512_setzero_si512();
#pragma GCC unroll 2
    for (int64_t g = g0; g < g1; g++) {                     // (unrolled by 2: +13-18% a core for 5-7 rows, Xeon 8468V)
        const __m512i w0 = _mm512_loadu_si512((const void *)(Wb + g * 128));
        const __m512i w1 = _mm512_loadu_si512((const void *)(Wb + g * 128 + 64));
        if (pf) {
            if (pc == 0) { _mm_prefetch((const char *)(pf + g * 128), _MM_HINT_T1); _mm_prefetch((const char *)(pf + g * 128 + 64), _MM_HINT_T1); pc = pn; }
            pc--;
        }
#pragma GCC unroll 8
        for (int r = 0; r < NR; r++) {
            const __m512i xb = _mm512_set1_epi32(*(const int32_t *)(X + r * ldx + 4 * g));
            a0[r] = _mm512_dpbusd_epi32(a0[r], xb, w0);
            a1[r] = _mm512_dpbusd_epi32(a1[r], xb, w1);
        }
    }
    const __m512i c0 = _mm512_slli_epi32(_mm512_loadu_si512((const void *)cs), 7);
    const __m512i c1 = _mm512_slli_epi32(_mm512_loadu_si512((const void *)(cs + 16)), 7);
#pragma GCC unroll 8
    for (int r = 0; r < NR; r++) {
        _mm512_storeu_si512((void *)t[r], _mm512_sub_epi32(a0[r], c0));
        _mm512_storeu_si512((void *)(t[r] + 16), _mm512_sub_epi32(a1[r], c1));
    }
}
#endif
#if defined(KERN_I8MM)
// smmla tile: rows in pairs (A packed [k8][pair][2 x 8]), columns in 4 sub-tiles of 8 (4 pairs): 16 accumulators of
// 2 x 2 each; weights [K / 8, 32, 8] of the block (16 bytes = a column pair's 8 k)
static inline __attribute__((always_inline)) void tile_mm_(const int8_t *Ap, const int NP, const int8_t *Wb, int64_t h0,
                                                           int64_t h1, int32_t t[8][32]) {
    for (int c = 0; c < 4; c++) {
        int32x4_t acc[4][4];
        for (int rp = 0; rp < NP; rp++) for (int cp = 0; cp < 4; cp++) acc[rp][cp] = vdupq_n_s32(0);
        for (int64_t h = h0; h < h1; h++) {
            const int8_t *wb = Wb + h * 256 + c * 64, *ap = Ap + (h - h0) * 64;
            const int8x16_t b0 = vld1q_s8(wb), b1 = vld1q_s8(wb + 16), b2 = vld1q_s8(wb + 32), b3 = vld1q_s8(wb + 48);
            for (int rp = 0; rp < NP; rp++) {
                const int8x16_t a = vld1q_s8(ap + rp * 16);
                acc[rp][0] = vmmlaq_s32(acc[rp][0], a, b0); acc[rp][1] = vmmlaq_s32(acc[rp][1], a, b1);
                acc[rp][2] = vmmlaq_s32(acc[rp][2], a, b2); acc[rp][3] = vmmlaq_s32(acc[rp][3], a, b3);
            }
        }
        for (int rp = 0; rp < NP; rp++)
            for (int cp = 0; cp < 4; cp++) {                // [r c, r c+1, r+1 c, r+1 c+1]
                const int j = 8 * c + 2 * cp;
                t[2 * rp][j] = vgetq_lane_s32(acc[rp][cp], 0); t[2 * rp][j + 1] = vgetq_lane_s32(acc[rp][cp], 1);
                t[2 * rp + 1][j] = vgetq_lane_s32(acc[rp][cp], 2); t[2 * rp + 1][j + 1] = vgetq_lane_s32(acc[rp][cp], 3);
            }
    }
}
#endif
// pf: the next weight block (same k range) to prefetch into L2 while this tile runs, or NULL
// pi, pn: this tile prefetches the lines g = pi (mod pn) of pf (the row-block tiles of one column block share the next
// block's prefetch, so the weight stream runs during all of their arithmetic)
#if defined(KERN_VNNI) && VNNI_ASM
// tile_vnni as one asm block per row count (fixed registers; gcc's intrinsic code moved / spilled accumulators)
static __attribute__((noinline)) void tile_a1_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm2\n\t"
        "vmovdqu64 64(%[w]), %%zmm3\n\t"
        "vpbroadcastd (%[p]), %%zmm4\n\t"
        "vpdpbusd %%zmm2, %%zmm4, %%zmm0\n\t"
        "vpdpbusd %%zmm3, %%zmm4, %%zmm1\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm2\n\t"
        "vmovdqu64 192(%[w]), %%zmm3\n\t"
        "vpbroadcastd 4(%[p]), %%zmm4\n\t"
        "vpdpbusd %%zmm2, %%zmm4, %%zmm0\n\t"
        "vpdpbusd %%zmm3, %%zmm4, %%zmm1\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm2\n\t"
        "vmovdqu64 64(%[cs]), %%zmm3\n\t"
        "vpslld $7, %%zmm2, %%zmm2\n\t"
        "vpslld $7, %%zmm3, %%zmm3\n\t"
        "vpsubd %%zmm2, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm3, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "memory", "cc");
}
static __attribute__((noinline)) void tile_a2_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm4\n\t"
        "vmovdqu64 64(%[w]), %%zmm5\n\t"
        "vpbroadcastd (%[p]), %%zmm6\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm7\n\t"
        "vpdpbusd %%zmm4, %%zmm6, %%zmm0\n\t"
        "vpdpbusd %%zmm5, %%zmm6, %%zmm1\n\t"
        "vpdpbusd %%zmm4, %%zmm7, %%zmm2\n\t"
        "vpdpbusd %%zmm5, %%zmm7, %%zmm3\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm4\n\t"
        "vmovdqu64 192(%[w]), %%zmm5\n\t"
        "vpbroadcastd 4(%[p]), %%zmm6\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm7\n\t"
        "vpdpbusd %%zmm4, %%zmm6, %%zmm0\n\t"
        "vpdpbusd %%zmm5, %%zmm6, %%zmm1\n\t"
        "vpdpbusd %%zmm4, %%zmm7, %%zmm2\n\t"
        "vpdpbusd %%zmm5, %%zmm7, %%zmm3\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm4\n\t"
        "vmovdqu64 64(%[cs]), %%zmm5\n\t"
        "vpslld $7, %%zmm4, %%zmm4\n\t"
        "vpslld $7, %%zmm5, %%zmm5\n\t"
        "vpsubd %%zmm4, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm5, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm4, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm5, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "memory", "cc");
}
static __attribute__((noinline)) void tile_a3_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm6\n\t"
        "vmovdqu64 64(%[w]), %%zmm7\n\t"
        "vpbroadcastd (%[p]), %%zmm8\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm9\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm10\n\t"
        "vpdpbusd %%zmm6, %%zmm8, %%zmm0\n\t"
        "vpdpbusd %%zmm7, %%zmm8, %%zmm1\n\t"
        "vpdpbusd %%zmm6, %%zmm9, %%zmm2\n\t"
        "vpdpbusd %%zmm7, %%zmm9, %%zmm3\n\t"
        "vpdpbusd %%zmm6, %%zmm10, %%zmm4\n\t"
        "vpdpbusd %%zmm7, %%zmm10, %%zmm5\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm6\n\t"
        "vmovdqu64 192(%[w]), %%zmm7\n\t"
        "vpbroadcastd 4(%[p]), %%zmm8\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm9\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm10\n\t"
        "vpdpbusd %%zmm6, %%zmm8, %%zmm0\n\t"
        "vpdpbusd %%zmm7, %%zmm8, %%zmm1\n\t"
        "vpdpbusd %%zmm6, %%zmm9, %%zmm2\n\t"
        "vpdpbusd %%zmm7, %%zmm9, %%zmm3\n\t"
        "vpdpbusd %%zmm6, %%zmm10, %%zmm4\n\t"
        "vpdpbusd %%zmm7, %%zmm10, %%zmm5\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm6\n\t"
        "vmovdqu64 64(%[cs]), %%zmm7\n\t"
        "vpslld $7, %%zmm6, %%zmm6\n\t"
        "vpslld $7, %%zmm7, %%zmm7\n\t"
        "vpsubd %%zmm6, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm7, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm6, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm7, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm6, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm7, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "memory", "cc");
}
static __attribute__((noinline)) void tile_a4_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "vpxord %%zmm6, %%zmm6, %%zmm6\n\t"
        "vpxord %%zmm7, %%zmm7, %%zmm7\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm8\n\t"
        "vmovdqu64 64(%[w]), %%zmm9\n\t"
        "vpbroadcastd (%[p]), %%zmm10\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm11\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm12\n\t"
        "vpbroadcastd (%[p],%[l3]), %%zmm13\n\t"
        "vpdpbusd %%zmm8, %%zmm10, %%zmm0\n\t"
        "vpdpbusd %%zmm9, %%zmm10, %%zmm1\n\t"
        "vpdpbusd %%zmm8, %%zmm11, %%zmm2\n\t"
        "vpdpbusd %%zmm9, %%zmm11, %%zmm3\n\t"
        "vpdpbusd %%zmm8, %%zmm12, %%zmm4\n\t"
        "vpdpbusd %%zmm9, %%zmm12, %%zmm5\n\t"
        "vpdpbusd %%zmm8, %%zmm13, %%zmm6\n\t"
        "vpdpbusd %%zmm9, %%zmm13, %%zmm7\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm8\n\t"
        "vmovdqu64 192(%[w]), %%zmm9\n\t"
        "vpbroadcastd 4(%[p]), %%zmm10\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm11\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm12\n\t"
        "vpbroadcastd 4(%[p],%[l3]), %%zmm13\n\t"
        "vpdpbusd %%zmm8, %%zmm10, %%zmm0\n\t"
        "vpdpbusd %%zmm9, %%zmm10, %%zmm1\n\t"
        "vpdpbusd %%zmm8, %%zmm11, %%zmm2\n\t"
        "vpdpbusd %%zmm9, %%zmm11, %%zmm3\n\t"
        "vpdpbusd %%zmm8, %%zmm12, %%zmm4\n\t"
        "vpdpbusd %%zmm9, %%zmm12, %%zmm5\n\t"
        "vpdpbusd %%zmm8, %%zmm13, %%zmm6\n\t"
        "vpdpbusd %%zmm9, %%zmm13, %%zmm7\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm8\n\t"
        "vmovdqu64 64(%[cs]), %%zmm9\n\t"
        "vpslld $7, %%zmm8, %%zmm8\n\t"
        "vpslld $7, %%zmm9, %%zmm9\n\t"
        "vpsubd %%zmm8, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm9, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm8, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm9, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm8, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm9, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        "vpsubd %%zmm8, %%zmm6, %%zmm6\n\t"
        "vpsubd %%zmm9, %%zmm7, %%zmm7\n\t"
        "vmovdqu64 %%zmm6, 384(%[t])\n\t"
        "vmovdqu64 %%zmm7, 448(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "memory", "cc");
}
static __attribute__((noinline)) void tile_a5_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "vpxord %%zmm6, %%zmm6, %%zmm6\n\t"
        "vpxord %%zmm7, %%zmm7, %%zmm7\n\t"
        "vpxord %%zmm8, %%zmm8, %%zmm8\n\t"
        "vpxord %%zmm9, %%zmm9, %%zmm9\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm10\n\t"
        "vmovdqu64 64(%[w]), %%zmm11\n\t"
        "vpbroadcastd (%[p]), %%zmm12\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm13\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm14\n\t"
        "vpbroadcastd (%[p],%[l3]), %%zmm15\n\t"
        "vpbroadcastd (%[q]), %%zmm16\n\t"
        "vpdpbusd %%zmm10, %%zmm12, %%zmm0\n\t"
        "vpdpbusd %%zmm11, %%zmm12, %%zmm1\n\t"
        "vpdpbusd %%zmm10, %%zmm13, %%zmm2\n\t"
        "vpdpbusd %%zmm11, %%zmm13, %%zmm3\n\t"
        "vpdpbusd %%zmm10, %%zmm14, %%zmm4\n\t"
        "vpdpbusd %%zmm11, %%zmm14, %%zmm5\n\t"
        "vpdpbusd %%zmm10, %%zmm15, %%zmm6\n\t"
        "vpdpbusd %%zmm11, %%zmm15, %%zmm7\n\t"
        "vpdpbusd %%zmm10, %%zmm16, %%zmm8\n\t"
        "vpdpbusd %%zmm11, %%zmm16, %%zmm9\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm10\n\t"
        "vmovdqu64 192(%[w]), %%zmm11\n\t"
        "vpbroadcastd 4(%[p]), %%zmm12\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm13\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm14\n\t"
        "vpbroadcastd 4(%[p],%[l3]), %%zmm15\n\t"
        "vpbroadcastd 4(%[q]), %%zmm16\n\t"
        "vpdpbusd %%zmm10, %%zmm12, %%zmm0\n\t"
        "vpdpbusd %%zmm11, %%zmm12, %%zmm1\n\t"
        "vpdpbusd %%zmm10, %%zmm13, %%zmm2\n\t"
        "vpdpbusd %%zmm11, %%zmm13, %%zmm3\n\t"
        "vpdpbusd %%zmm10, %%zmm14, %%zmm4\n\t"
        "vpdpbusd %%zmm11, %%zmm14, %%zmm5\n\t"
        "vpdpbusd %%zmm10, %%zmm15, %%zmm6\n\t"
        "vpdpbusd %%zmm11, %%zmm15, %%zmm7\n\t"
        "vpdpbusd %%zmm10, %%zmm16, %%zmm8\n\t"
        "vpdpbusd %%zmm11, %%zmm16, %%zmm9\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "add $8, %[q]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm10\n\t"
        "vmovdqu64 64(%[cs]), %%zmm11\n\t"
        "vpslld $7, %%zmm10, %%zmm10\n\t"
        "vpslld $7, %%zmm11, %%zmm11\n\t"
        "vpsubd %%zmm10, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm11, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm10, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm11, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm10, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm11, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        "vpsubd %%zmm10, %%zmm6, %%zmm6\n\t"
        "vpsubd %%zmm11, %%zmm7, %%zmm7\n\t"
        "vmovdqu64 %%zmm6, 384(%[t])\n\t"
        "vmovdqu64 %%zmm7, 448(%[t])\n\t"
        "vpsubd %%zmm10, %%zmm8, %%zmm8\n\t"
        "vpsubd %%zmm11, %%zmm9, %%zmm9\n\t"
        "vmovdqu64 %%zmm8, 512(%[t])\n\t"
        "vmovdqu64 %%zmm9, 576(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "memory", "cc");
}
static __attribute__((noinline)) void tile_a6_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "vpxord %%zmm6, %%zmm6, %%zmm6\n\t"
        "vpxord %%zmm7, %%zmm7, %%zmm7\n\t"
        "vpxord %%zmm8, %%zmm8, %%zmm8\n\t"
        "vpxord %%zmm9, %%zmm9, %%zmm9\n\t"
        "vpxord %%zmm10, %%zmm10, %%zmm10\n\t"
        "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm12\n\t"
        "vmovdqu64 64(%[w]), %%zmm13\n\t"
        "vpbroadcastd (%[p]), %%zmm14\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm15\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm16\n\t"
        "vpbroadcastd (%[p],%[l3]), %%zmm17\n\t"
        "vpbroadcastd (%[q]), %%zmm18\n\t"
        "vpbroadcastd (%[q],%[ld]), %%zmm19\n\t"
        "vpdpbusd %%zmm12, %%zmm14, %%zmm0\n\t"
        "vpdpbusd %%zmm13, %%zmm14, %%zmm1\n\t"
        "vpdpbusd %%zmm12, %%zmm15, %%zmm2\n\t"
        "vpdpbusd %%zmm13, %%zmm15, %%zmm3\n\t"
        "vpdpbusd %%zmm12, %%zmm16, %%zmm4\n\t"
        "vpdpbusd %%zmm13, %%zmm16, %%zmm5\n\t"
        "vpdpbusd %%zmm12, %%zmm17, %%zmm6\n\t"
        "vpdpbusd %%zmm13, %%zmm17, %%zmm7\n\t"
        "vpdpbusd %%zmm12, %%zmm18, %%zmm8\n\t"
        "vpdpbusd %%zmm13, %%zmm18, %%zmm9\n\t"
        "vpdpbusd %%zmm12, %%zmm19, %%zmm10\n\t"
        "vpdpbusd %%zmm13, %%zmm19, %%zmm11\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm12\n\t"
        "vmovdqu64 192(%[w]), %%zmm13\n\t"
        "vpbroadcastd 4(%[p]), %%zmm14\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm15\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm16\n\t"
        "vpbroadcastd 4(%[p],%[l3]), %%zmm17\n\t"
        "vpbroadcastd 4(%[q]), %%zmm18\n\t"
        "vpbroadcastd 4(%[q],%[ld]), %%zmm19\n\t"
        "vpdpbusd %%zmm12, %%zmm14, %%zmm0\n\t"
        "vpdpbusd %%zmm13, %%zmm14, %%zmm1\n\t"
        "vpdpbusd %%zmm12, %%zmm15, %%zmm2\n\t"
        "vpdpbusd %%zmm13, %%zmm15, %%zmm3\n\t"
        "vpdpbusd %%zmm12, %%zmm16, %%zmm4\n\t"
        "vpdpbusd %%zmm13, %%zmm16, %%zmm5\n\t"
        "vpdpbusd %%zmm12, %%zmm17, %%zmm6\n\t"
        "vpdpbusd %%zmm13, %%zmm17, %%zmm7\n\t"
        "vpdpbusd %%zmm12, %%zmm18, %%zmm8\n\t"
        "vpdpbusd %%zmm13, %%zmm18, %%zmm9\n\t"
        "vpdpbusd %%zmm12, %%zmm19, %%zmm10\n\t"
        "vpdpbusd %%zmm13, %%zmm19, %%zmm11\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "add $8, %[q]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm12\n\t"
        "vmovdqu64 64(%[cs]), %%zmm13\n\t"
        "vpslld $7, %%zmm12, %%zmm12\n\t"
        "vpslld $7, %%zmm13, %%zmm13\n\t"
        "vpsubd %%zmm12, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm13, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm12, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm13, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm12, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm13, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        "vpsubd %%zmm12, %%zmm6, %%zmm6\n\t"
        "vpsubd %%zmm13, %%zmm7, %%zmm7\n\t"
        "vmovdqu64 %%zmm6, 384(%[t])\n\t"
        "vmovdqu64 %%zmm7, 448(%[t])\n\t"
        "vpsubd %%zmm12, %%zmm8, %%zmm8\n\t"
        "vpsubd %%zmm13, %%zmm9, %%zmm9\n\t"
        "vmovdqu64 %%zmm8, 512(%[t])\n\t"
        "vmovdqu64 %%zmm9, 576(%[t])\n\t"
        "vpsubd %%zmm12, %%zmm10, %%zmm10\n\t"
        "vpsubd %%zmm13, %%zmm11, %%zmm11\n\t"
        "vmovdqu64 %%zmm10, 640(%[t])\n\t"
        "vmovdqu64 %%zmm11, 704(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "memory", "cc");
}
static __attribute__((noinline)) void tile_a7_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "vpxord %%zmm6, %%zmm6, %%zmm6\n\t"
        "vpxord %%zmm7, %%zmm7, %%zmm7\n\t"
        "vpxord %%zmm8, %%zmm8, %%zmm8\n\t"
        "vpxord %%zmm9, %%zmm9, %%zmm9\n\t"
        "vpxord %%zmm10, %%zmm10, %%zmm10\n\t"
        "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
        "vpxord %%zmm12, %%zmm12, %%zmm12\n\t"
        "vpxord %%zmm13, %%zmm13, %%zmm13\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm14\n\t"
        "vmovdqu64 64(%[w]), %%zmm15\n\t"
        "vpbroadcastd (%[p]), %%zmm16\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm17\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm18\n\t"
        "vpbroadcastd (%[p],%[l3]), %%zmm19\n\t"
        "vpbroadcastd (%[q]), %%zmm20\n\t"
        "vpbroadcastd (%[q],%[ld]), %%zmm21\n\t"
        "vpbroadcastd (%[q],%[ld],2), %%zmm22\n\t"
        "vpdpbusd %%zmm14, %%zmm16, %%zmm0\n\t"
        "vpdpbusd %%zmm15, %%zmm16, %%zmm1\n\t"
        "vpdpbusd %%zmm14, %%zmm17, %%zmm2\n\t"
        "vpdpbusd %%zmm15, %%zmm17, %%zmm3\n\t"
        "vpdpbusd %%zmm14, %%zmm18, %%zmm4\n\t"
        "vpdpbusd %%zmm15, %%zmm18, %%zmm5\n\t"
        "vpdpbusd %%zmm14, %%zmm19, %%zmm6\n\t"
        "vpdpbusd %%zmm15, %%zmm19, %%zmm7\n\t"
        "vpdpbusd %%zmm14, %%zmm20, %%zmm8\n\t"
        "vpdpbusd %%zmm15, %%zmm20, %%zmm9\n\t"
        "vpdpbusd %%zmm14, %%zmm21, %%zmm10\n\t"
        "vpdpbusd %%zmm15, %%zmm21, %%zmm11\n\t"
        "vpdpbusd %%zmm14, %%zmm22, %%zmm12\n\t"
        "vpdpbusd %%zmm15, %%zmm22, %%zmm13\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm14\n\t"
        "vmovdqu64 192(%[w]), %%zmm15\n\t"
        "vpbroadcastd 4(%[p]), %%zmm16\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm17\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm18\n\t"
        "vpbroadcastd 4(%[p],%[l3]), %%zmm19\n\t"
        "vpbroadcastd 4(%[q]), %%zmm20\n\t"
        "vpbroadcastd 4(%[q],%[ld]), %%zmm21\n\t"
        "vpbroadcastd 4(%[q],%[ld],2), %%zmm22\n\t"
        "vpdpbusd %%zmm14, %%zmm16, %%zmm0\n\t"
        "vpdpbusd %%zmm15, %%zmm16, %%zmm1\n\t"
        "vpdpbusd %%zmm14, %%zmm17, %%zmm2\n\t"
        "vpdpbusd %%zmm15, %%zmm17, %%zmm3\n\t"
        "vpdpbusd %%zmm14, %%zmm18, %%zmm4\n\t"
        "vpdpbusd %%zmm15, %%zmm18, %%zmm5\n\t"
        "vpdpbusd %%zmm14, %%zmm19, %%zmm6\n\t"
        "vpdpbusd %%zmm15, %%zmm19, %%zmm7\n\t"
        "vpdpbusd %%zmm14, %%zmm20, %%zmm8\n\t"
        "vpdpbusd %%zmm15, %%zmm20, %%zmm9\n\t"
        "vpdpbusd %%zmm14, %%zmm21, %%zmm10\n\t"
        "vpdpbusd %%zmm15, %%zmm21, %%zmm11\n\t"
        "vpdpbusd %%zmm14, %%zmm22, %%zmm12\n\t"
        "vpdpbusd %%zmm15, %%zmm22, %%zmm13\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "add $8, %[q]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm14\n\t"
        "vmovdqu64 64(%[cs]), %%zmm15\n\t"
        "vpslld $7, %%zmm14, %%zmm14\n\t"
        "vpslld $7, %%zmm15, %%zmm15\n\t"
        "vpsubd %%zmm14, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm15, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm15, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm15, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm6, %%zmm6\n\t"
        "vpsubd %%zmm15, %%zmm7, %%zmm7\n\t"
        "vmovdqu64 %%zmm6, 384(%[t])\n\t"
        "vmovdqu64 %%zmm7, 448(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm8, %%zmm8\n\t"
        "vpsubd %%zmm15, %%zmm9, %%zmm9\n\t"
        "vmovdqu64 %%zmm8, 512(%[t])\n\t"
        "vmovdqu64 %%zmm9, 576(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm10, %%zmm10\n\t"
        "vpsubd %%zmm15, %%zmm11, %%zmm11\n\t"
        "vmovdqu64 %%zmm10, 640(%[t])\n\t"
        "vmovdqu64 %%zmm11, 704(%[t])\n\t"
        "vpsubd %%zmm14, %%zmm12, %%zmm12\n\t"
        "vpsubd %%zmm15, %%zmm13, %%zmm13\n\t"
        "vmovdqu64 %%zmm12, 768(%[t])\n\t"
        "vmovdqu64 %%zmm13, 832(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "memory", "cc");
}
static __attribute__((noinline)) void tile_a8_(const uint8_t *X, int64_t ldx, const int8_t *Wb, int64_t g0, int64_t g1,
                                                 const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
    const uint8_t *p = X + 4 * g0, *q = X + 4 * ldx + 4 * g0;
    const int8_t *w = Wb + g0 * 128, *pfp = pf ? pf + g0 * 128 : Wb;
    int64_t n = g1 - g0, pc = pf ? pi : INT64_MAX, pnn = pn, l3 = 3 * ldx;
    __asm__ volatile(
        "vpxord %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpxord %%zmm1, %%zmm1, %%zmm1\n\t"
        "vpxord %%zmm2, %%zmm2, %%zmm2\n\t"
        "vpxord %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpxord %%zmm4, %%zmm4, %%zmm4\n\t"
        "vpxord %%zmm5, %%zmm5, %%zmm5\n\t"
        "vpxord %%zmm6, %%zmm6, %%zmm6\n\t"
        "vpxord %%zmm7, %%zmm7, %%zmm7\n\t"
        "vpxord %%zmm8, %%zmm8, %%zmm8\n\t"
        "vpxord %%zmm9, %%zmm9, %%zmm9\n\t"
        "vpxord %%zmm10, %%zmm10, %%zmm10\n\t"
        "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
        "vpxord %%zmm12, %%zmm12, %%zmm12\n\t"
        "vpxord %%zmm13, %%zmm13, %%zmm13\n\t"
        "vpxord %%zmm14, %%zmm14, %%zmm14\n\t"
        "vpxord %%zmm15, %%zmm15, %%zmm15\n\t"
        "test %[n], %[n]\n\t"
        "jz 3f\n\t"
        "1:\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 20f\n\t"
        "prefetcht1 (%[pf])\n\t"
        "prefetcht1 64(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "20:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 (%[w]), %%zmm16\n\t"
        "vmovdqu64 64(%[w]), %%zmm17\n\t"
        "vpbroadcastd (%[p]), %%zmm18\n\t"
        "vpbroadcastd (%[p],%[ld]), %%zmm19\n\t"
        "vpbroadcastd (%[p],%[ld],2), %%zmm20\n\t"
        "vpbroadcastd (%[p],%[l3]), %%zmm21\n\t"
        "vpbroadcastd (%[q]), %%zmm22\n\t"
        "vpbroadcastd (%[q],%[ld]), %%zmm23\n\t"
        "vpbroadcastd (%[q],%[ld],2), %%zmm24\n\t"
        "vpbroadcastd (%[q],%[l3]), %%zmm25\n\t"
        "vpdpbusd %%zmm16, %%zmm18, %%zmm0\n\t"
        "vpdpbusd %%zmm17, %%zmm18, %%zmm1\n\t"
        "vpdpbusd %%zmm16, %%zmm19, %%zmm2\n\t"
        "vpdpbusd %%zmm17, %%zmm19, %%zmm3\n\t"
        "vpdpbusd %%zmm16, %%zmm20, %%zmm4\n\t"
        "vpdpbusd %%zmm17, %%zmm20, %%zmm5\n\t"
        "vpdpbusd %%zmm16, %%zmm21, %%zmm6\n\t"
        "vpdpbusd %%zmm17, %%zmm21, %%zmm7\n\t"
        "vpdpbusd %%zmm16, %%zmm22, %%zmm8\n\t"
        "vpdpbusd %%zmm17, %%zmm22, %%zmm9\n\t"
        "vpdpbusd %%zmm16, %%zmm23, %%zmm10\n\t"
        "vpdpbusd %%zmm17, %%zmm23, %%zmm11\n\t"
        "vpdpbusd %%zmm16, %%zmm24, %%zmm12\n\t"
        "vpdpbusd %%zmm17, %%zmm24, %%zmm13\n\t"
        "vpdpbusd %%zmm16, %%zmm25, %%zmm14\n\t"
        "vpdpbusd %%zmm17, %%zmm25, %%zmm15\n\t"
        "test %[pc], %[pc]\n\t"
        "jnz 21f\n\t"
        "prefetcht1 128(%[pf])\n\t"
        "prefetcht1 192(%[pf])\n\t"
        "mov %[pn], %[pc]\n\t"
        "21:\n\t"
        "dec %[pc]\n\t"
        "vmovdqu64 128(%[w]), %%zmm16\n\t"
        "vmovdqu64 192(%[w]), %%zmm17\n\t"
        "vpbroadcastd 4(%[p]), %%zmm18\n\t"
        "vpbroadcastd 4(%[p],%[ld]), %%zmm19\n\t"
        "vpbroadcastd 4(%[p],%[ld],2), %%zmm20\n\t"
        "vpbroadcastd 4(%[p],%[l3]), %%zmm21\n\t"
        "vpbroadcastd 4(%[q]), %%zmm22\n\t"
        "vpbroadcastd 4(%[q],%[ld]), %%zmm23\n\t"
        "vpbroadcastd 4(%[q],%[ld],2), %%zmm24\n\t"
        "vpbroadcastd 4(%[q],%[l3]), %%zmm25\n\t"
        "vpdpbusd %%zmm16, %%zmm18, %%zmm0\n\t"
        "vpdpbusd %%zmm17, %%zmm18, %%zmm1\n\t"
        "vpdpbusd %%zmm16, %%zmm19, %%zmm2\n\t"
        "vpdpbusd %%zmm17, %%zmm19, %%zmm3\n\t"
        "vpdpbusd %%zmm16, %%zmm20, %%zmm4\n\t"
        "vpdpbusd %%zmm17, %%zmm20, %%zmm5\n\t"
        "vpdpbusd %%zmm16, %%zmm21, %%zmm6\n\t"
        "vpdpbusd %%zmm17, %%zmm21, %%zmm7\n\t"
        "vpdpbusd %%zmm16, %%zmm22, %%zmm8\n\t"
        "vpdpbusd %%zmm17, %%zmm22, %%zmm9\n\t"
        "vpdpbusd %%zmm16, %%zmm23, %%zmm10\n\t"
        "vpdpbusd %%zmm17, %%zmm23, %%zmm11\n\t"
        "vpdpbusd %%zmm16, %%zmm24, %%zmm12\n\t"
        "vpdpbusd %%zmm17, %%zmm24, %%zmm13\n\t"
        "vpdpbusd %%zmm16, %%zmm25, %%zmm14\n\t"
        "vpdpbusd %%zmm17, %%zmm25, %%zmm15\n\t"
        "add $256, %[w]\n\t"
        "add $256, %[pf]\n\t"
        "add $8, %[p]\n\t"
        "add $8, %[q]\n\t"
        "sub $2, %[n]\n\t"
        "jnz 1b\n\t"
        "3:\n\t"
        "vmovdqu64 (%[cs]), %%zmm16\n\t"
        "vmovdqu64 64(%[cs]), %%zmm17\n\t"
        "vpslld $7, %%zmm16, %%zmm16\n\t"
        "vpslld $7, %%zmm17, %%zmm17\n\t"
        "vpsubd %%zmm16, %%zmm0, %%zmm0\n\t"
        "vpsubd %%zmm17, %%zmm1, %%zmm1\n\t"
        "vmovdqu64 %%zmm0, (%[t])\n\t"
        "vmovdqu64 %%zmm1, 64(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm2, %%zmm2\n\t"
        "vpsubd %%zmm17, %%zmm3, %%zmm3\n\t"
        "vmovdqu64 %%zmm2, 128(%[t])\n\t"
        "vmovdqu64 %%zmm3, 192(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm4, %%zmm4\n\t"
        "vpsubd %%zmm17, %%zmm5, %%zmm5\n\t"
        "vmovdqu64 %%zmm4, 256(%[t])\n\t"
        "vmovdqu64 %%zmm5, 320(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm6, %%zmm6\n\t"
        "vpsubd %%zmm17, %%zmm7, %%zmm7\n\t"
        "vmovdqu64 %%zmm6, 384(%[t])\n\t"
        "vmovdqu64 %%zmm7, 448(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm8, %%zmm8\n\t"
        "vpsubd %%zmm17, %%zmm9, %%zmm9\n\t"
        "vmovdqu64 %%zmm8, 512(%[t])\n\t"
        "vmovdqu64 %%zmm9, 576(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm10, %%zmm10\n\t"
        "vpsubd %%zmm17, %%zmm11, %%zmm11\n\t"
        "vmovdqu64 %%zmm10, 640(%[t])\n\t"
        "vmovdqu64 %%zmm11, 704(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm12, %%zmm12\n\t"
        "vpsubd %%zmm17, %%zmm13, %%zmm13\n\t"
        "vmovdqu64 %%zmm12, 768(%[t])\n\t"
        "vmovdqu64 %%zmm13, 832(%[t])\n\t"
        "vpsubd %%zmm16, %%zmm14, %%zmm14\n\t"
        "vpsubd %%zmm17, %%zmm15, %%zmm15\n\t"
        "vmovdqu64 %%zmm14, 896(%[t])\n\t"
        "vmovdqu64 %%zmm15, 960(%[t])\n\t"
        : [p] "+r"(p), [q] "+r"(q), [w] "+r"(w), [pf] "+r"(pfp), [n] "+r"(n), [pc] "+r"(pc)
        : [ld] "r"(ldx), [l3] "r"(l3), [pn] "r"(pnn), [cs] "r"(cs), [t] "r"(t)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "memory", "cc");
}
#endif
static inline void tile_p_(const uint8_t *X, int64_t ldx, int nr, const int8_t *Wb, int64_t g0, int64_t g1,
                           const int32_t *cs, int32_t t[8][32], const int8_t *pf, int pi, int pn) {
#if defined(KERN_VNNI) && VNNI_ASM
    if (!((g1 - g0) & 1)) {
        switch (nr) {
        case 8: tile_a8_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 7: tile_a7_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 6: tile_a6_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 5: tile_a5_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 4: tile_a4_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 3: tile_a3_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        case 2: tile_a2_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        default: tile_a1_(X, ldx, Wb, g0, g1, cs, t, pf, pi, pn); return;
        }
    }
#endif
#if defined(KERN_VNNI)
    switch (nr) {
    case 8: tile_vnni(X, ldx, 8, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 7: tile_vnni(X, ldx, 7, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 6: tile_vnni(X, ldx, 6, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 5: tile_vnni(X, ldx, 5, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 4: tile_vnni(X, ldx, 4, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 3: tile_vnni(X, ldx, 3, Wb, g0, g1, cs, t, pf, pi, pn); break;
    case 2: tile_vnni(X, ldx, 2, Wb, g0, g1, cs, t, pf, pi, pn); break;
    default: tile_vnni(X, ldx, 1, Wb, g0, g1, cs, t, pf, pi, pn); break;
    }
#elif defined(KERN_I8MM)
    (void)pf; (void)cs; (void)pi; (void)pn;
    const int64_t h0 = g0 / 2, h1 = g1 / 2, nh = h1 - h0;  // g0, g1 even (k ranges of multiples of 8)
    int8_t Ap[(3072 / 8) * 64];                             // A pairs: k <= 3072
    if (nh > 3072 / 8) return;
    const int np = (nr + 1) / 2;
    for (int rp = 0; rp < np; rp++) {
        const int8_t *x0 = (const int8_t *)X + (2 * rp) * ldx + 8 * h0;
        const int8_t *x1 = 2 * rp + 1 < nr ? (const int8_t *)X + (2 * rp + 1) * ldx + 8 * h0 : NULL;
        for (int64_t h = 0; h < nh; h++) {
            vst1_s8(Ap + h * 64 + rp * 16, vld1_s8(x0 + 8 * h));
            vst1_s8(Ap + h * 64 + rp * 16 + 8, x1 ? vld1_s8(x1 + 8 * h) : vdup_n_s8(0));
        }
    }
    int32_t tt[8][32];
    switch (np) {
    case 4: tile_mm_(Ap, 4, Wb, h0, h1, tt); break;
    case 3: tile_mm_(Ap, 3, Wb, h0, h1, tt); break;
    case 2: tile_mm_(Ap, 2, Wb, h0, h1, tt); break;
    default: tile_mm_(Ap, 1, Wb, h0, h1, tt); break;
    }
    for (int r = 0; r < nr; r++) memcpy(t[r], tt[r], sizeof(int32_t) * 32);
#elif defined(KERN_SDOT)
    (void)pf; (void)pi; (void)pn;
    int r = 0;
    for (; r + 1 < nr; r += 2) {                            // two rows share each weight load
        int32x4_t a[8], b[8];
        for (int i = 0; i < 8; i++) a[i] = b[i] = vdupq_n_s32(0);
        for (int64_t g = g0; g < g1; g++) {
            uint32_t xa, xb;
            memcpy(&xa, X + r * ldx + 4 * g, 4); memcpy(&xb, X + (r + 1) * ldx + 4 * g, 4);
            const int8x16_t va = vreinterpretq_s8_u32(vdupq_n_u32(xa)), vb = vreinterpretq_s8_u32(vdupq_n_u32(xb));
            const int8_t *wb = Wb + g * 128;
            for (int i = 0; i < 8; i++) {
                const int8x16_t w = vld1q_s8(wb + 16 * i);
                a[i] = vdotq_s32(a[i], va, w); b[i] = vdotq_s32(b[i], vb, w);
            }
        }
        for (int i = 0; i < 8; i++) { vst1q_s32(t[r] + 4 * i, a[i]); vst1q_s32(t[r + 1] + 4 * i, b[i]); }
    }
    for (; r < nr; r++) {
        int32x4_t a[8];
        for (int i = 0; i < 8; i++) a[i] = vdupq_n_s32(0);
        for (int64_t g = g0; g < g1; g++) {
            uint32_t xa;
            memcpy(&xa, X + r * ldx + 4 * g, 4);
            const int8x16_t va = vreinterpretq_s8_u32(vdupq_n_u32(xa));
            for (int i = 0; i < 8; i++) a[i] = vdotq_s32(a[i], va, vld1q_s8(Wb + g * 128 + 16 * i));
        }
        for (int i = 0; i < 8; i++) vst1q_s32(t[r] + 4 * i, a[i]);
    }
    (void)cs;
#else
    (void)pf; (void)pi; (void)pn;
    for (int r = 0; r < nr; r++)
        for (int jj = 0; jj < 32; jj++) {
            int32_t acc = 0;
            for (int64_t g = g0; g < g1; g++)
                for (int b = 0; b < 4; b++)
                    acc += (int32_t)X[r * ldx + 4 * g + b] * (int32_t)Wb[g * 128 + jj * 4 + b];
            t[r][jj] = acc - 128 * cs[jj];
        }
#endif
}
static inline void tile_(const uint8_t *X, int64_t ldx, int nr, const int8_t *Wb, int64_t g0, int64_t g1,
                         const int32_t *cs, int32_t t[8][32], const int8_t *pf) {
    tile_p_(X, ldx, nr, Wb, g0, g1, cs, t, pf, 0, 1);
}

static inline void norm8s_row(const int64_t *x, int64_t dm, const int64_t *G, int64_t mN, int64_t shN, uint8_t *X) {
    int64_t m = 0;
#pragma omp simd reduction(max : m)
    for (int64_t i = 0; i < dm; i++) { const int64_t a = x[i] < 0 ? -x[i] : x[i]; m = a > m ? a : m; }
    int64_t s0 = blen_(m) - 18; if (s0 < 0) s0 = 0;
    int64_t ss = 0;
#pragma omp simd reduction(+ : ss)
    for (int64_t i = 0; i < dm; i++) { const int64_t v = x[i] >> s0; ss += v * v; }
    const int64_t n = isqrt_(ss);
    const int64_t R = shl_(mN, 30) / (n + 1);
    const int64_t half = (((int64_t)1) << shN) >> 1;
#pragma omp simd
    for (int64_t i = 0; i < dm; i++) {
        const int64_t y = ((x[i] >> s0) * R + (1 << 15)) >> 16;
        int64_t z = (y * G[i] + half) >> shN;
        z = z < -127 ? -127 : (z > 127 ? 127 : z);
        X[i] = (uint8_t)(z + XOFF);
    }
}

// iv2.IntV2M.norm8 (dynamic): X (offset XOFF) and the row's rs, rs0 (cpu_fused.norm8)
static inline void norm8_row(const int64_t *x, int64_t dm, const int64_t *G, uint8_t *X, int64_t *rs, int64_t *rs0) {
    int64_t m = 0;
#pragma omp simd reduction(max : m)
    for (int64_t i = 0; i < dm; i++) { const int64_t a = x[i] < 0 ? -x[i] : x[i]; m = a > m ? a : m; }
    int64_t s0 = blen_(m) - 18; if (s0 < 0) s0 = 0;
    int64_t ss = 0, M = 1;
#pragma omp simd reduction(+ : ss) reduction(max : M)
    for (int64_t i = 0; i < dm; i++) {
        const int64_t v = x[i] >> s0, u = v * G[i], a = u < 0 ? -u : u;
        ss += v * v;
        M = a > M ? a : M;
    }
    const int64_t nn = isqrt_(ss) + 1;
#pragma omp simd
    for (int64_t i = 0; i < dm; i++) {
        const int64_t u = (x[i] >> s0) * G[i], a = u < 0 ? -u : u, q = (a * 254 + M) / (2 * M);
        X[i] = (uint8_t)((u < 0 ? -q : q) + XOFF);
    }
    const int64_t v = shl_(M, 16) / nn;
    int64_t r0 = blen_(v) - 16; if (r0 < 0) r0 = 0;
    *rs = v >> r0;
    *rs0 = r0;
}

// q / k head: normalize to TQ, gain, RoPE, requant(. mm, sh) clamped to +-lim (cpu_fused.qk) -> out[128]
static inline void qk_row(const int32_t *raw, const int64_t *Gn, int64_t mm, int64_t sh, int64_t lim, const int64_t *c,
                          const int64_t *s, int64_t *out) {
    int64_t m = 0;
#pragma omp simd reduction(max : m)
    for (int i = 0; i < HD; i++) { const int64_t a = raw[i] < 0 ? -(int64_t)raw[i] : raw[i]; m = a > m ? a : m; }
    int64_t s0 = blen_(m) - 18; if (s0 < 0) s0 = 0;
    int64_t ss = 0, X[HD], Y[HD];
#pragma omp simd reduction(+ : ss)
    for (int i = 0; i < HD; i++) { const int64_t v = (int64_t)raw[i] >> s0; ss += v * v; }
    const int64_t n = isqrt_(ss);
    const int64_t R = shl_((1 << 15) - 64, 30) / (n + 1);
#pragma omp simd
    for (int i = 0; i < HD; i++) {
        const int64_t xn = ((((int64_t)raw[i]) >> s0) * R + (1 << 29)) >> 30;
        X[i] = (xn * Gn[i] + (1 << 13)) >> 14;
    }
#pragma omp simd
    for (int i = 0; i < HD / 2; i++) {
        const int64_t a = X[i], b = X[i + HD / 2];
        Y[i] = ((a * c[i] - b * s[i] + (1 << 13)) >> 14) * mm;
        Y[i + HD / 2] = ((b * c[i] + a * s[i] + (1 << 13)) >> 14) * mm;
    }
    if (sh >= 0) {
        const int64_t half = (((int64_t)1) << sh) >> 1;
#pragma omp simd
        for (int i = 0; i < HD; i++) { const int64_t v = (Y[i] + half) >> sh; out[i] = v < -lim ? -lim : (v > lim ? lim : v); }
    } else {
#pragma omp simd
        for (int i = 0; i < HD; i++) { const int64_t v = shl_(Y[i], -sh); out[i] = v < -lim ? -lim : (v > lim ? lim : v); }
    }
}

// x [R, dm] int64, rpos [R]; cos / sin [*, 64] int64 -> q8 [R, H, 128] int8, SH [R, H] int64, and the rows' keys and
// values written into the int8 cache (cpu.CCache i8 form: K4, KS, V4, kp8 of this layer, stride NS) at slot rslot[r] and
// cache index cs = pos (global) or the ring's (pos < sinks + Wr: pos, else sinks + (pos - sinks) mod Wr).
// Scratch: Xs u8 [R, dm], qkv int32 [R, (H + 2 hk) 128].
// one row's head h of layer_pre_b's heads+cache: q heads (RoPE, int8, shift) into q8 / SH, k heads (RoPE) and v heads
// into the slot's cache (K4 / KS / kp8, V4) at the position's cache slot
struct hc_s {
    const layer_t *L; const int32_t *qkv; const int64_t *rpos, *rslot, *cosT, *sinT;
    int8_t *q8; int64_t *SH; int8_t *K4; int32_t *KS; int8_t *V4; int64_t *kp8; int64_t NS, ring, sinks, Wr;
};
static inline void hc_item_(const struct hc_s *hc, int64_t r, int64_t h) {
    const layer_t *L = hc->L;
    const int64_t H = L->H, hk = L->hk, N = (H + 2 * hk) * HD, NS = hc->NS, p = hc->rpos[r], sl = hc->rslot[r];
    const int64_t cs = !hc->ring || p < hc->sinks + hc->Wr ? p : hc->sinks + (p - hc->sinks) % hc->Wr;
    const int32_t *raw = hc->qkv + r * N + h * HD;
    const int64_t *c = hc->cosT + p * (HD / 2), *s = hc->sinT + p * (HD / 2);
    int64_t o[HD];
    if (h < H) {
        qk_row(raw, L->Gq, L->mq, L->shq, 16383, c, s, o);
        int64_t m = 0;
#pragma omp simd reduction(max : m)
        for (int i = 0; i < HD; i++) { const int64_t a = o[i] < 0 ? -o[i] : o[i]; m = a > m ? a : m; }
        int64_t e = blen_(m) - 7; if (e < 0) e = 0;
        int8_t *qo = hc->q8 + (r * H + h) * HD;
#if KERN_VNNI
        q8_rq_(o, e, qo, HD);
#else
#pragma omp simd
        for (int i = 0; i < HD; i++) { const int64_t v = rqp_(o[i], e); qo[i] = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v)); }
#endif
        hc->SH[r * H + h] = L->SHp - e;
    } else if (h < H + hk) {
        qk_row(raw, L->Gk, L->mk, L->shk, 127, c, s, o);
        const int64_t g = h - H, base = (sl * hk + g) * 32 * NS;
        int32_t ks = 0;
        for (int i = 0; i < HD; i++) { hc->K4[base * 4 + KIX(i >> 2, cs) + (i & 3)] = (int8_t)o[i]; ks += (int32_t)o[i]; }
        hc->KS[(sl * hk + g) * NS + cs] = ks;
        __atomic_store_n(hc->kp8 + sl * NS + cs, p, __ATOMIC_RELAXED);   // every kv head writes the same p (HCF: concurrently)
    } else {
        const int64_t g = h - H - hk, base = ((sl * hk + g) * (NS / 4) + cs / 4) * HD * 4 + cs % 4;
        for (int i = 0; i < HD; i++) hc->V4[base + i * 4] = (int8_t)clamp_(raw[i], -127, 127);
    }
}
// HCF: the heads of attention task t's rows (slot U[t / HK], kv head g = t % HK): k, v and the q heads of g's group;
// that task alone reads them (its slot's cache, its queries), so no barrier between
static void hc_task_(const struct hc_s *c, int64_t t, int64_t HK, int64_t H, int64_t T, const int64_t *idx) {
    const int64_t u = t / HK, g = t % HK, G = H / HK;
    for (int64_t j = 0; j < T; j++) {
        const int64_t r = idx[u * T + j];
        if (r < 0) continue;
        hc_item_(c, r, H + g);
        hc_item_(c, r, H + HK + g);
        for (int64_t a = 0; a < G; a++) hc_item_(c, r, g * G + a);
    }
}

// PFOWN: what a layer GEMM's tile (cb, rb) prefetches. Not the thread's last column block: the next block, spread over the
// thread's row blocks of this one. Its last block: the thread's own first block of the next GEMM (nw), instead of the block
// after its range, which another thread is loading (o and down have 32 blocks: from 32 threads on every prefetch was such a
// second load, and every phase's first block came cold). Few rows only: with many the weights are reused from L2.
#if !KERN_DYN && KGRID && PF_SPREAD
#ifndef PFOWN
#define PFOWN 1
#endif
#endif
#if PFOWN
static inline int64_t pfcol_(const kt_t *kt, int64_t N, int64_t nrb) {     // first column block of this thread (kgrid_)
    return N >= KSPLIT2D_MUL * kt->nt ? kt->it * N / kt->nt : kt->it * N * nrb / kt->nt / nrb;
}
static inline const int8_t *pfown_(const kt_t *kt, const int8_t *W, int64_t step, int64_t N, int64_t nrb, int64_t cb, int64_t rb,
                                   const int8_t *nw, int *pi, int *pn) {
    const int64_t t = kt->it, nt = kt->nt;
    if (nrb > RCB) {
        *pi = PFI_(rb); *pn = PFN_(rb, nrb);
        return cb + PFD < N ? W + (cb + PFD) * step : NULL;
    }
    int64_t last, r0 = 0, r1 = nrb;
    if (N >= KSPLIT2D_MUL * nt) last = (t + 1) * N / nt - 1;
    else {
        const int64_t a = t * N * nrb / nt, b = (t + 1) * N * nrb / nt;
        last = (b - 1) / nrb;
        if (cb == a / nrb) r0 = a % nrb;
        if (cb == last) r1 = (b - 1) % nrb + 1;
    }
    *pi = (int)(rb - r0); *pn = (int)(r1 - r0);
    return cb < last ? W + (cb + 1) * step : nw;
}
#define PFNEXT(W, STEP, N) ((W) ? (const int8_t *)(W) + pfcol_(kt, N, nrb) * (STEP) : NULL)
#define PFW_(W, STEP, N, CB, NW) int pi_, pn_; const int8_t *pw_ = pfown_(kt, W, STEP, N, nrb, CB, rb, NW, &pi_, &pn_)
#else
#define PFNEXT(W, STEP, N) NULL
#define PFW_(W, STEP, N, CB, NW)                                                                                        \
    const int pi_ = PFI_(rb), pn_ = PFN_(rb, nrb);                                                                      \
    const int8_t *pw_ = PFT_(rb, nrb) && (CB) + PFD < (N) ? (W) + ((CB) + PFD) * (STEP) : NULL; (void)(NW)
#endif
static void layer_pre_b(kt_t *kt, const layer_t *L, int64_t R, const int64_t *x, const int64_t *rpos, const int64_t *cosT,
              const int64_t *sinT, int8_t *q8, int64_t *SH, int8_t *K4, int32_t *KS, int8_t *V4, int64_t *kp8,
              const int64_t *rslot, int64_t NS, int64_t ring, int64_t sinks, int64_t Wr, uint8_t *Xs, int32_t *qkv,
              int64_t *rw, int hcf) {
    const int64_t dm = L->dm, H = L->H, hk = L->hk, N = (H + 2 * hk) * HD, nrb = (R + RBS - 1) / RBS, ncb = N / 32;
    {
KPROF(0)
        KFOR(r, R) {
            if (L->s1) norm8s_row(x + r * dm, dm, L->G1, L->mN1, L->shN1, Xs + r * dm);
            else norm8_row(x + r * dm, dm, L->G1, Xs + r * dm, rw + r, rw + R + r);
        }
        kbar_(kt);
KPROF(1)
#if KERN_SME
        const int sme = kt->Y && R >= SME_MIN_R;
        if (sme) sme_gemm_(kt, Xs, dm, R, dm, L->Wqkv, N, kt->Y, L->CSqkv);
#endif
        const int8_t *nw = PFNEXT(L->Wo, 32 * H * HD, dm / 32);
        KLOOP(ncb, nrb, cb, rb) {
            const int64_t r0 = RB0_(rb, nrb, R);
            const int nr = (int)(RB0_(rb + 1, nrb, R) - r0);
            int32_t tt[8][32];
            PFW_(L->Wqkv, 32 * dm, ncb, cb, nw);
            KTILE(sme, N, cb * 32, tt, tile_p_(Xs + r0 * dm, dm, nr, L->Wqkv + cb * 32 * dm, 0, dm / 4, L->CSqkv + cb * 32, tt,
                  pw_, pi_, pn_));
            const int64_t *mj = L->mqkv + cb * 32, *sj = L->shqkv + cb * 32;
            for (int r = 0; r < nr; r++) {
                int32_t *q = qkv + (r0 + r) * N + cb * 32;
                if (L->s1) {
#if KERN_VNNI
                    ep_q32_(tt[r], mj, sj, q);
#else
#pragma omp simd
                    for (int jj = 0; jj < 32; jj++) q[jj] = (int32_t)rqp_((int64_t)tt[r][jj] * mj[jj], sj[jj]);
#endif
                } else {
                    const int64_t rs = rw[r0 + r], rs0 = rw[R + r0 + r];
#pragma omp simd
                    for (int jj = 0; jj < 32; jj++) q[jj] = (int32_t)rqg_((int64_t)tt[r][jj] * rs * mj[jj], sj[jj] - rs0);
                }
            }
        }
KBAR
KPROF(2)
        if (!hcf) {                                         // (HCF: in the attention tasks)
        const struct hc_s hc = {L, qkv, rpos, rslot, cosT, sinT, q8, SH, K4, KS, V4, kp8, NS, ring, sinks, Wr};
        KFOR(t, R * (H + 2 * hk)) {
            const int64_t r = t / (H + 2 * hk), h = t % (H + 2 * hk);
#if CW_PF
            if (t + CW_PF < t_e) {                          // the cache lines a later task writes (cold: read for ownership)
                const int64_t t2 = t + CW_PF, r2 = t2 / (H + 2 * hk), h2 = t2 % (H + 2 * hk), p2 = rpos[r2];
                const int64_t cs2 = !ring || p2 < sinks + Wr ? p2 : sinks + (p2 - sinks) % Wr, sl2 = rslot[r2];
                if (h2 >= H && h2 < H + hk) {
                    const int64_t b2 = (sl2 * hk + h2 - H) * 32 * NS;
                    for (int i = 0; i < 32; i++) __builtin_prefetch(K4 + b2 * 4 + KIX(i, cs2), 1, 3);
                } else if (h2 >= H + hk) {
                    const int64_t b2 = ((sl2 * hk + h2 - H - hk) * (NS / 4) + cs2 / 4) * HD * 4;
                    for (int i = 0; i < 8; i++) __builtin_prefetch(V4 + b2 + i * 64, 1, 3);
                }
            }
#endif
            hc_item_(&hc, r, h);
        }
        kbar_(kt);
        }
KPROF(3)
    }
}

int layer_pre(const layer_t *L, int64_t R, const int64_t *x, const int64_t *rpos, const int64_t *cosT,
              const int64_t *sinT, int8_t *q8, int64_t *SH, int8_t *K4, int32_t *KS, int8_t *V4, int64_t *kp8,
              const int64_t *rslot, int64_t NS, int64_t ring, int64_t sinks, int64_t Wr, uint8_t *Xs, int32_t *qkv,
              int64_t *rw, int64_t nthreads) {
    KTEAM(nthreads) layer_pre_b(kt, L, R, x, rpos, cosT, sinT, q8, SH, K4, KS, V4, kp8, rslot, NS, ring, sinks, Wr, Xs, qkv, rw, 0);
    return 0;
}

// x [R, dm] int64 -> xo [R, dm] the residual after the layer; o [R, H 128] int64 attention output.
// Scratch: A u8 [R, H 128], x1 int64 [R, dm], X2 u8 [R, dm], h int32 [R, dff], d8 u8 [R, dff], e int64 [R, dff / 128].
// Dynamic forms: rw [4 R] per-row scales (norm 2: rs, rs0; site d: rs, rs0), h64 int64 [R, dff] (site d input, no cap).
static void layer_post_b(kt_t *kt, const layer_t *L, int64_t R, const int64_t *x, int64_t *xo, const int64_t *o, const int64_t *sig, uint8_t *A, int64_t *x1,
               uint8_t *X2, int32_t *h, uint8_t *d8, int64_t *e, int64_t *rw, int64_t *h64, int aq_done) {
    const int64_t dm = L->dm, KO = L->H * HD, dff = L->dff, nrb = (R + RBS - 1) / RBS, nb = dff / 128;
    const int64_t cap = (int64_t)127 << L->decap;
    {
KPROF(0)
        if (!aq_done) {                                     // (step_native: done in the attention tasks, AQF)
        KFOR(r, R) {
            const int64_t *orow = o + r * KO, sa = L->sa, *ev = L->ev;
            uint8_t *Ar = A + r * KO;
#pragma omp simd
            for (int64_t i = 0; i < KO; i++) {
                const int64_t v = rqp_(shl_(orow[i], ev[i]), sa);
                Ar[i] = (uint8_t)((v < -127 ? -127 : (v > 127 ? 127 : v)) + XOFF);
            }
        }
        kbar_(kt);
        }
KPROF(11)
#if KERN_SME
        const int sme = kt->Y && R >= SME_MIN_R;
        if (sme) sme_gemm_(kt, A, KO, R, KO, L->Wo, dm, kt->Y, L->CSo);
#endif
        const int8_t *nwg = PFNEXT(L->Wgu, 32 * dm, dff / 32), *nwd = PFNEXT(L->Wd, 32 * dff, dm / 32);   // (nwd: 96 KB a
        const layer_t *Ln = kt->Ln;                         // block: its first 64 KB, half with each of g and u)
        const int8_t *nwq = Ln ? PFNEXT(Ln->Wqkv, 32 * dm, (L->H + 2 * L->hk) * HD / 32) : NULL;
        (void)nwq;
        KLOOP(dm / 32, nrb, cb, rb) {
            const int64_t r0 = RB0_(rb, nrb, R);
            const int nr = (int)(RB0_(rb + 1, nrb, R) - r0);
            int32_t tt[8][32];
            PFW_(L->Wo, 32 * KO, dm / 32, cb, nwg);
            KTILE(sme, dm, cb * 32, tt, tile_p_(A + r0 * KO, KO, nr, L->Wo + cb * 32 * KO, 0, KO / 4, L->CSo + cb * 32, tt,
                  pw_, pi_, pn_));
            const int64_t *mj = L->mo + cb * 32, *sj = L->sho + cb * 32;
            for (int r = 0; r < nr; r++) {
                const int64_t *xr = x + (r0 + r) * dm + cb * 32;
                int64_t *yr = x1 + (r0 + r) * dm + cb * 32;
#if KERN_VNNI && EPRES
                ep_res32_(tt[r], mj, sj, xr, yr);
#else
#pragma omp simd
                for (int jj = 0; jj < 32; jj++) {
                    const int64_t v = xr[jj] + rqp_((int64_t)tt[r][jj] * mj[jj], sj[jj]);
                    yr[jj] = v < -SATV ? -SATV : (v > SATV ? SATV : v);
                }
#endif
            }
        }
KBAR
KPROF(12)
        KFOR(r, R) {
            if (L->s2) norm8s_row(x1 + r * dm, dm, L->G2, L->mN2, L->shN2, X2 + r * dm);
            else norm8_row(x1 + r * dm, dm, L->G2, X2 + r * dm, rw + r, rw + R + r);
        }
        kbar_(kt);
KPROF(13)
#if KERN_SME
        if (sme) sme_gemm_(kt, X2, dm, R, dm, L->Wgu, 2 * dff, kt->Y, L->CSgu);
#endif
        KLOOP(dff / 32, nrb, p, rb) {                       // gate block p and up block p together -> h
            const int64_t r0 = RB0_(rb, nrb, R);
            const int nr = (int)(RB0_(rb + 1, nrb, R) - r0);
            int32_t tg[8][32], tu[8][32];
            PFW_(L->Wgu, 32 * dm, dff / 32, p, nwd);
            const int8_t *pu_ = !pw_ ? NULL : (pw_ == nwd ? nwd + 32 * dm : pw_ + dff * dm);
            KTILE(sme, 2 * dff, p * 32, tg, tile_p_(X2 + r0 * dm, dm, nr, L->Wgu + p * 32 * dm, 0, dm / 4, L->CSgu + p * 32, tg,
                  pw_, pi_, pn_));
            KTILE(sme, 2 * dff, dff + p * 32, tu, tile_p_(X2 + r0 * dm, dm, nr, L->Wgu + (dff / 32 + p) * 32 * dm, 0, dm / 4, L->CSgu + dff + p * 32, tu,
                  pu_, pi_, pn_));
            const int64_t *mg = L->mgu + p * 32, *sg_ = L->shgu + p * 32, *mu = L->mgu + dff + p * 32, *su = L->shgu + dff + p * 32;
#ifdef KEXP_NOEPI
            if (tg[0][0] == 12345 && tu[0][0] == 1) h[0] = 1;
            continue;
#endif
            if (L->gu32) {                                  // static norm 2, |m| < 2^31, |g|, |u| < 2^30, sh >= 0
                const int32_t *mg3 = L->mgu32 + p * 32, *mu3 = L->mgu32 + dff + p * 32;
                const int64_t *sp = L->sigp;
                for (int r = 0; r < nr; r++) {
                    int32_t *hr_ = h + (r0 + r) * dff + p * 32;
#if KERN_VNNI
                    ep_gu_(tg[r], tu[r], mg, sg_, mu, su, sp, cap, hr_);
                    continue;
#endif
#pragma omp simd
                    for (int jj = 0; jj < 32; jj++) {
                        const int32_t g = (int32_t)(((int64_t)tg[r][jj] * mg3[jj] + ((((int64_t)1) << sg_[jj]) >> 1)) >> sg_[jj]);
                        const int32_t u = (int32_t)(((int64_t)tu[r][jj] * mu3[jj] + ((((int64_t)1) << su[jj]) >> 1)) >> su[jj]);
                        const int32_t a = g < 0 ? -g : g;
                        const int32_t idx = (a >> 6) > 1024 ? 1024 : (a >> 6);
                        const int32_t fr = idx >= 1024 ? 0 : (a & 63);
                        const int64_t pr = sp[idx];
                        const int32_t s0 = (int32_t)pr, d = (int32_t)(pr >> 32);
                        int32_t sg = s0 + ((d * fr + 32) >> 6);
                        sg = g < 0 ? 65536 - sg : sg;
                        const int32_t t1 = (int32_t)(((int64_t)g * sg + (1 << 15)) >> 16);
                        const int64_t hv = ((int64_t)t1 * u + (1 << 11)) >> 12;
                        hr_[jj] = (int32_t)(hv < -cap ? -cap : (hv > cap ? cap : hv));
                    }
                }
                continue;
            }
            for (int r = 0; r < nr; r++) {
                int32_t *hr_ = h + (r0 + r) * dff + p * 32;
                int64_t *h6 = h64 + (r0 + r) * dff + p * 32;
                const int64_t rs = L->s2 ? 1 : rw[r0 + r], rs0 = L->s2 ? 0 : rw[R + r0 + r];
                const int64_t blk = L->dblock;
#pragma omp simd
                for (int jj = 0; jj < 32; jj++) {
                    const int64_t g = rqg_((int64_t)tg[r][jj] * rs * mg[jj], sg_[jj] - rs0);
                    const int64_t u = rqg_((int64_t)tu[r][jj] * rs * mu[jj], su[jj] - rs0);
                    const int64_t a = g < 0 ? -g : g;
                    const int64_t idx = (a >> 6) > 1024 ? 1024 : (a >> 6);
                    const int64_t fr = idx >= 1024 ? 0 : (a & 63);
                    const int64_t s0 = sig[idx], s1 = sig[idx + 1];
                    int64_t sg = s0 + (((s1 - s0) * fr + 32) >> 6);
                    sg = g < 0 ? 65536 - sg : sg;
                    const int64_t hv = (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12;
                    if (blk) hr_[jj] = (int32_t)(hv < -cap ? -cap : (hv > cap ? cap : hv));
                    else h6[jj] = hv;
                }
            }
        }
KBAR
KPROF(14)
        if (!L->dblock) {                                   // site d: static step, or req8 + rowscale of the row
            KFOR(r, R) {
                const int64_t *hr_ = h64 + r * dff;
                uint8_t *dq = d8 + r * dff;
                if (L->sd) {
#pragma omp simd
                    for (int64_t i = 0; i < dff; i++) { const int64_t v = rqg_(hr_[i], L->sdv); dq[i] = (uint8_t)((v < -127 ? -127 : (v > 127 ? 127 : v)) + XOFF); }
                    rw[2 * R + r] = 1; rw[3 * R + r] = 0;
                } else {
                    int64_t M = 1;
#pragma omp simd reduction(max : M)
                    for (int64_t i = 0; i < dff; i++) { const int64_t a = hr_[i] < 0 ? -hr_[i] : hr_[i]; M = a > M ? a : M; }
#pragma omp simd
                    for (int64_t i = 0; i < dff; i++) {
                        const int64_t a = hr_[i] < 0 ? -hr_[i] : hr_[i], q = (a * 254 + M) / (2 * M);
                        dq[i] = (uint8_t)((hr_[i] < 0 ? -q : q) + XOFF);
                    }
                    int64_t r0_ = blen_(M) - 16; if (r0_ < 0) r0_ = 0;
                    rw[2 * R + r] = M >> r0_; rw[3 * R + r] = r0_;
                }
            }
            kbar_(kt);
        } else {
        KFOR(t, R * nb) {
            const int64_t r = t / nb, b = t % nb;
            const int32_t *hb = h + r * dff + b * 128;
            int32_t m = 0;
#pragma omp simd reduction(max : m)
            for (int i = 0; i < 128; i++) { const int32_t a = hb[i] < 0 ? -hb[i] : hb[i]; m = a > m ? a : m; }
            int64_t ee = blen_(m) - 7; if (ee < 0) ee = 0;
            e[r * nb + b] = ee;
            uint8_t *dq = d8 + r * dff + b * 128;
#if KERN_VNNI
            d8_rq_(hb, ee, dq, 128);
#else
#pragma omp simd
            for (int i = 0; i < 128; i++) { const int64_t v = rqp_(hb[i], ee); dq[i] = (uint8_t)((v < -127 ? -127 : (v > 127 ? 127 : v)) + XOFF); }
#endif
        }
        kbar_(kt);
        }
KPROF(15)
#if KERN_SME
        const int smd = SME_DOWN && sme && R >= SME_DOWN_MIN && L->dblock == 128;    // acc [R, dm] int64 in kt->Y
        if (smd) sme_down_(kt, d8, R, dff, L->Wd, dm, L->CSd, e, (int64_t *)kt->Y);
#else
        const int smd = 0;
#endif
        KLOOP(dm / 32, nrb, cb, rb) {
            const int64_t r0 = RB0_(rb, nrb, R);
            const int nr = (int)(RB0_(rb + 1, nrb, R) - r0);
            int64_t acc[8][32];
            memset(acc, 0, sizeof(acc));
            PFW_(L->Wd, 32 * dff, dm / 32, cb, nwq);
#if KERN_SME
            if (smd) for (int r = 0; r < nr; r++) memcpy(acc[r], (const int64_t *)kt->Y + (r0 + r) * dm + cb * 32, sizeof acc[r]);
#endif
            if (!L->dblock) {                               // one GEMM over dff, y = requant(t rs md, shd - rs0)
                int32_t tt[8][32];
                tile_p_(d8 + r0 * dff, dff, nr, L->Wd + cb * 32 * dff, 0, dff / 4, L->CSd + cb * 32, tt,
                      pw_, pi_, pn_);
                const int64_t *mj = L->md + cb * 32, *sj = L->shd + cb * 32;
                for (int r = 0; r < nr; r++) {
                    const int64_t rs = rw[2 * R + r0 + r], rs0 = rw[3 * R + r0 + r];
                    const int64_t *xr = x1 + (r0 + r) * dm + cb * 32;
                    int64_t *yr = xo + (r0 + r) * dm + cb * 32;
#pragma omp simd
                    for (int jj = 0; jj < 32; jj++) {
                        const int64_t v = xr[jj] + rqg_((int64_t)tt[r][jj] * rs * mj[jj], sj[jj] - rs0);
                        yr[jj] = v < -SATV ? -SATV : (v > SATV ? SATV : v);
                    }
                }
                continue;
            }
            for (int64_t b = 0; b < nb && !smd; b++) {
                int32_t tt[8][32];
                tile_p_(d8 + r0 * dff, dff, nr, L->Wd + cb * 32 * dff, b * 32, (b + 1) * 32, L->CSd + b * dm + cb * 32, tt,
                      pw_, pi_, pn_);
                for (int r = 0; r < nr; r++) {
                    const int64_t ee = e[(r0 + r) * nb + b];
#pragma omp simd
                    for (int jj = 0; jj < 32; jj++) acc[r][jj] += shl_(tt[r][jj], ee);
                }
            }
            const int64_t *mj = L->md + cb * 32, *sj = L->shd + cb * 32;
            for (int r = 0; r < nr; r++) {
                const int64_t *xr = x1 + (r0 + r) * dm + cb * 32;
                int64_t *yr = xo + (r0 + r) * dm + cb * 32;
#if KERN_VNNI && EPRES
                ep_res64_(acc[r], mj, sj, xr, yr);
#else
#pragma omp simd
                for (int jj = 0; jj < 32; jj++) {
                    const int64_t v = xr[jj] + rqp_(acc[r][jj] * mj[jj], sj[jj]);
                    yr[jj] = v < -SATV ? -SATV : (v > SATV ? SATV : v);
                }
#endif
            }
        }
KBAR
KPROF(16)
    }
}

int layer_post(const layer_t *L, int64_t R, const int64_t *x, int64_t *xo, const int64_t *o, const int64_t *sig, uint8_t *A, int64_t *x1,
               uint8_t *X2, int32_t *h, uint8_t *d8, int64_t *e, int64_t *rw, int64_t *h64, int64_t nthreads) {
    KTEAM(nthreads) layer_post_b(kt, L, R, x, xo, o, sig, A, x1, X2, h, d8, e, rw, h64, 0);
    return 0;
}

// decode.bstar: b*[i] = the largest b in [0, 2^30) with (b / 2^30) * w < pos + 1 (win [n, 2] = (w, pos) float64), by
// bisection with the same IEEE double operations as range.c's scaled (a division by 2^30, one product: nothing fused)
static inline int bs_ok_(int64_t b, double w, double p1) {   // b in [0, 2^30]: (b / 2^30) * w < p1 (b = 2^30: false)
    if (b >= ((int64_t)1 << 30)) return 0;
    const volatile double sc = ((double)b / 1073741824.0) * w;
    return sc < p1;
}
void bstar_rows(const double *win, int64_t n, int64_t *out) {   // ok(b) is monotone in b (exact b / 2^30, rounding is
    for (int64_t i = 0; i < n; i++) {                          // monotone): a guess with ok(g), not ok(g + 1) is b*
        const double w = win[2 * i], p1 = win[2 * i + 1] + 1.0;
        if (w > 0 && p1 > 0 && p1 / w < 1.0) {              // guess floor(p1 / w 2^30), moved by the predicate a few steps
            int64_t g = (int64_t)(p1 / w * 1073741824.0);
            if (g > ((int64_t)1 << 30) - 1) g = ((int64_t)1 << 30) - 1;
            if (g < 0) g = 0;
            for (int k = 0; k < 4 && g > 0 && !bs_ok_(g, w, p1); k++) g--;
            for (int k = 0; k < 4 && bs_ok_(g + 1, w, p1); k++) g++;
            if (bs_ok_(g, w, p1) && !bs_ok_(g + 1, w, p1)) { out[i] = g; continue; }
        }
        int64_t lo = 0, hi = (int64_t)1 << 30;            // ok(lo), not ok(hi)
        while (hi - lo > 1) {
            const int64_t mid = (lo + hi) >> 1;
            const volatile double sc = ((double)mid / 1073741824.0) * w;
            if (sc < p1) lo = mid; else hi = mid;
        }
        out[i] = lo;
    }
}

// iv3.embed: out [n, dm] = requant(W8[tok] * Mm[tok], sh) (sh <= 0: a left shift; > 0: rounded half up)
int embed_rows(const int64_t *tok, int64_t n, const int8_t *W8, const int64_t *Mm, int64_t dm, int64_t sh, int64_t *out,
               int64_t nthreads) {
    KTEAM(nthreads) KFOR(r, n) {
        const int8_t *w = W8 + tok[r] * dm;
        const int64_t m = Mm[tok[r]];
        int64_t *o = out + r * dm;
        if (sh <= 0) {
            const int64_t ls = -sh;
#pragma omp simd
            for (int64_t j = 0; j < dm; j++) o[j] = (int64_t)((uint64_t)((int64_t)w[j] * m) << ls);
        } else {
            const int64_t half = (int64_t)1 << (sh - 1);
#pragma omp simd
            for (int64_t j = 0; j < dm; j++) o[j] = ((int64_t)w[j] * m + half) >> sh;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// head in two parts, so the head weights stream once per step however many queries follow:
// head_prep: rows' logits (in chunks through lg) -> M [n] (row max) and PB [n, nbk + 1] (prefix sums of w = exp_cdf[M - lg]
// over 256-column blocks: PB[b] = Pre(256 b), PB[nbk] = C).
// head_query: (s, cdf(s), cdf(s + 1)) of queried rows from M, PB and at most two blocks of recomputed logits per row.
#ifndef HPRE_BM
#define HPRE_BM 1                                           // head prefix pass in (block, row) order
#endif
#ifndef HEAD_PF
#define HEAD_PF 1                                           // blocks ahead to prefetch (0: none)
#endif
#ifndef HEAD_RBS
#if defined(KERN_VNNI) && !VNNI_ASM
#define HEAD_RBS 6                                          // head_prep rows per tile (VNNI intrinsics: 6 rows -17% vs 7 (spills))
#else
#define HEAD_RBS RBS
#endif
#endif
static inline void head_tile(const uint8_t *xu, int nr, const int8_t *Wp, const int32_t *Wcs, int64_t VP, int64_t j0,
                             int32_t t[8][32], int pf, int pi, int pn) {   // rows of 1024, columns j0 .. j0 + 31 of the packed
    const int64_t jn = j0 + 32 * HEAD_PF;                                    // head; pi, pn as tile_p_
    tile_p_(xu, 1024, nr, Wp + j0 * 1024, 0, 256, Wcs + j0, t, pf && HEAD_PF && jn < VP ? Wp + jn * 1024 : NULL, pi, pn);
}

static void blk_logits(const uint8_t *xu, const int8_t *Wp, const int32_t *Wcs, int64_t VP, int64_t Vc, const int64_t *mv,
                       int64_t hrr, int64_t shr, int64_t j0, int64_t j1, int32_t *v) {   // v[j - j0], j0 % 32 == 0
    for (int64_t jt = j0; jt < j1; jt += 32) {
        int32_t t[8][32];
        head_tile(xu, 1, Wp, Wcs, VP, jt, t, 0, 0, 1);
        for (int jj = 0; jj < 32 && jt + jj < j1; jj++) {
            const int64_t j = jt + jj;
            if (j >= Vc) { v[j - j0] = INT32_MIN; continue; }
            int64_t x = requant_((int64_t)t[0][jj] * mv[j] * hrr, shr);
            v[j - j0] = (int32_t)clamp_(x, -((int64_t)1 << 30), (int64_t)1 << 30);
        }
    }
}

// head_prep's epilogue of row r, columns j0 .. j0 + 31: raw dot products t -> logits lg (int32), the row's max in Mt
static inline void head_epi_(const int32_t *t, int64_t r, int64_t j0, const int64_t *hr, const int64_t *sh, const int64_t *mv,
                             int64_t Vc, int64_t VP, int32_t *lg, int64_t *Mt) {
    const int64_t h = hr[r], s = sh[r], *mvj = mv + j0;
    int32_t *o = lg + r * VP + j0;
    int64_t mx = Mt[r];
    if (j0 + 32 <= Vc && s >= 0) {                          // the common case, vectorised
        const int64_t half = (((int64_t)1) << s) >> 1, lim = (int64_t)1 << 30;
#pragma omp simd reduction(max : mx)
        for (int jj = 0; jj < 32; jj++) {
            int64_t v = ((int64_t)t[jj] * mvj[jj] * h + half) >> s;
            v = v < -lim ? -lim : (v > lim ? lim : v);
            o[jj] = (int32_t)v;
            mx = v > mx ? v : mx;
        }
    } else {
        for (int jj = 0; jj < 32; jj++) {
            const int64_t j = j0 + jj;
            if (j >= Vc) { o[jj] = INT32_MIN; continue; }
            const int64_t v = clamp_(requant_((int64_t)t[jj] * mv[j] * h, s), -((int64_t)1 << 30), (int64_t)1 << 30);
            o[jj] = (int32_t)v;
            if (v > mx) mx = v;
        }
    }
    Mt[r] = mx;
}
#if KERN_SME
#ifndef SME_HEAD
#define SME_HEAD 1
#endif
#ifndef SME_HEAD_MIN
#define SME_HEAD_MIN 32                                     // rows from which head_prep uses SME
#endif
#endif
static int head_prep_impl(const int8_t *X8, int64_t n, const int8_t *Wp, const int32_t *Wcs, int64_t Vc, int64_t VP, const int64_t *mv,
              const int64_t *hr, const int64_t *sh, const int64_t *exp_cdf, int32_t *lg, int64_t *M, int64_t *PB,
              int64_t nthreads) {
    const int64_t nb = VP / 32, nbk = (Vc + HB - 1) / HB;
    if (n > 64) return -2;
    uint8_t *xu = malloc(1024 * (n > 0 ? n : 1));
    if (!xu) return -1;
    for (int64_t i = 0; i < 1024 * n; i++) xu[i] = (uint8_t)(X8[i] + XOFF);
    for (int64_t r = 0; r < n; r++) M[r] = INT64_MIN;
#if KERN_SME
    const int64_t R32 = n / 32;                             // full 32-row groups (SME or sdot); the rest rows: sdot threads
    int8_t *Xp = NULL;                                      // SME: rows packed in 16-row groups [256, 16, 4]
    if (SME_HEAD && n >= SME_HEAD_MIN && (Xp = calloc(2 * R32 * 1024 * 16, 1)) != NULL)
        for (int64_t r = 0; r < R32 * 32; r++)
            for (int64_t k = 0; k < 256; k++) memcpy(Xp + (r / 16) * 16384 + (k * 16 + r % 16) * 4, X8 + r * 1024 + 4 * k, 4);
#endif
    KTEAM(nthreads) {
        int64_t Mt[64];
        for (int64_t r = 0; r < n && r < 64; r++) Mt[r] = INT64_MIN;
KPROF(0)
#if KERN_SME
        if (Xp) {                                           // tasks (column block, 32-row group): SME on SME_THREADS
            const int64_t j = kdyn_(kt), ntask = nb * R32;  // threads, sdot tiles on the rest (the same raw ints)
            int32_t Yl[32 * 32];
            const int sme = kt->it < sme_nt_(kt->nt);
            if (!sme)                                       // the partial row group's column blocks first
                for (;;) {
                    const int64_t b = __atomic_fetch_add(&kt->sh->qn0[j], 1, __ATOMIC_RELAXED);
                    if (b >= nb || R32 * 32 >= n) break;
                    for (int64_t r0 = R32 * 32; r0 < n; r0 += 8) {
                        const int nr = (int)(n - r0 < 8 ? n - r0 : 8);
                        int32_t t[8][32];
                        head_tile(xu + r0 * 1024, nr, Wp, Wcs, VP, b * 32, t, 0, 0, 1);
                        for (int r = 0; r < nr; r++) head_epi_(t[r], r0 + r, b * 32, hr, sh, mv, Vc, VP, lg, Mt);
                    }
                }
            for (;;) {
                const int64_t tk = __atomic_fetch_add(&kt->sh->q[j], 1, __ATOMIC_RELAXED);
                if (tk >= ntask) break;
                const int64_t b = tk / R32, rg = tk % R32, j0 = b * 32, ra = rg * 32, rb_ = ra + 32 < n ? ra + 32 : n;
                if (sme) {
                    sme_task_(Xp + 2 * rg * 16384, Xp + (2 * rg + 1) * 16384, Wp + j0 * 1024, 256, Yl, 32);
                    for (int64_t r = ra; r < rb_; r++) head_epi_(Yl + (r - ra) * 32, r, j0, hr, sh, mv, Vc, VP, lg, Mt);
                } else
                    for (int64_t r0 = ra; r0 < rb_; r0 += 8) {
                        const int nr = (int)(rb_ - r0 < 8 ? rb_ - r0 : 8);
                        int32_t t[8][32];
                        head_tile(xu + r0 * 1024, nr, Wp, Wcs, VP, j0, t, 0, 0, 1);
                        for (int r = 0; r < nr; r++) head_epi_(t[r], r0 + r, j0, hr, sh, mv, Vc, VP, lg, Mt);
                    }
            }
        } else
#endif
        KFOR(b, nb) {
            const int64_t j0 = b * 32;
            int32_t t[8][32];
            const int64_t nhb = (n + HEAD_RBS - 1) / HEAD_RBS;   // row blocks of at most HEAD_RBS rows, balanced
            for (int64_t hb = 0; hb < nhb; hb++) {
                const int64_t r0 = hb * n / nhb;
                const int nr = (int)((hb + 1) * n / nhb - r0);
                head_tile(xu + r0 * 1024, nr, Wp, Wcs, VP, j0, t, PF_SPREAD || hb == 0, PF_SPREAD ? (int)hb : 0, PF_SPREAD ? (int)nhb : 1);
                for (int r = 0; r < nr; r++) head_epi_(t[r], r0 + r, j0, hr, sh, mv, Vc, VP, lg, Mt);
            }
        }
        kbar_(kt);
KPROF(20)
        for (int64_t r = 0; r < n; r++) kmax_(M + r, Mt[r]);
        kbar_(kt);
        const int bm = HPRE_BM && n * (VP / kt->nt) * 4 <= ((int64_t)1 << 20);   // a thread's logits fit in its L2 (88
        KFOR(t, n * nbk) {                                  // threads): block-major, summing the blocks it wrote
            const int64_t r = bm ? t % n : t / nbk, bb = bm ? t / n : t % nbk, m = M[r];
            const int32_t *o = lg + r * VP;
            const int64_t e = (bb + 1) * HB < Vc ? (bb + 1) * HB : Vc;
            int64_t sb = 0;
#pragma omp simd reduction(+ : sb)
            for (int64_t j = bb * HB; j < e; j++) { const int64_t d = m - o[j]; sb += exp_cdf[d > 17407 ? 17407 : d]; }
            PB[r * (nbk + 1) + bb + 1] = sb;
        }
        kbar_(kt);
KPROF(21)
    }
#if KERN_SME
    free(Xp);
#endif
    for (int64_t r = 0; r < n; r++) {
        int64_t *p = PB + r * (nbk + 1);
        p[0] = 0;
        for (int64_t bb = 0; bb < nbk; bb++) p[bb + 1] += p[bb];
    }
    free(xu);
    return 0;
}

int head_prep(const int8_t *X8, int64_t n, const int8_t *Wp, const int32_t *Wcs, int64_t Vc, int64_t VP, const int64_t *mv,
              const int64_t *hr, const int64_t *sh, const int64_t *exp_cdf, int32_t *lg, int64_t *M, int64_t *PB,
              int64_t nthreads) {
    PIN_ENTER
    const int rc = head_prep_impl(X8, n, Wp, Wcs, Vc, VP, mv, hr, sh, exp_cdf, lg, M, PB, nthreads);
    PIN_LEAVE
    return rc;
}

static int head_query_impl(const int8_t *X8, int64_t nq, const int64_t *rows, const int8_t *Wp, const int32_t *Wcs, int64_t Vc,
               int64_t VP, const int64_t *mv, const int64_t *hr, const int64_t *sh, const int64_t *exp_cdf, const int64_t *M,
               const int64_t *PB, int64_t mode, const int64_t *key, const int64_t *dd, const int64_t *Lm, int64_t *out,
               int64_t nthreads) {
    const int64_t nbk = (Vc + HB - 1) / HB;
    KTEAM(nthreads) KDFOR(i, nq, 1) {
        const int64_t r = rows[i], m = M[r];
        const int64_t *pb = PB + r * (nbk + 1);
        uint8_t xu[1024];
        for (int k = 0; k < 1024; k++) xu[k] = (uint8_t)(X8[r * 1024 + k] + XOFF);
        int32_t v[HB];
        qctx c;
        const int64_t C = pb[nbk];
        c.k = blen_(C) - 32; if (c.k < 0) c.k = 0;
        c.Cs = C >> c.k; c.Bq = ((int64_t)1 << 30) - 2 * Vc; c.Lm = Lm[i]; c.Rm = (c.Bq * c.Lm) >> 16; c.dd = dd[i];
        // Pre(j) for 0 <= j <= Vc from the block sums and block j / HB's logits (loaded into v when needed)
        int64_t vb = -1;
#define PRE_(jx, res) do { const int64_t j_ = (jx), b_ = j_ / HB; \
            if (j_ >= Vc) { res = C; break; } \
            if (b_ != vb) { blk_logits(xu, Wp, Wcs, VP, Vc, mv, hr[r], sh[r], b_ * HB, (b_ + 1) * HB < Vc ? (b_ + 1) * HB : Vc, v); vb = b_; } \
            int64_t p_ = pb[b_]; \
            for (int64_t q = b_ * HB; q < j_; q++) { const int64_t d_ = m - v[q - b_ * HB]; p_ += exp_cdf[d_ > 17407 ? 17407 : d_]; } \
            res = p_; } while (0)
        int64_t s;
        if (mode == 1) {
            s = key[i];
        } else {
            const int64_t kk = key[i];
            int64_t lo_b = 0, hi_b = Vc / HB;               // largest b: cdf(HB b) <= key (cdf(0) = 0)
            while (lo_b < hi_b) {
                const int64_t mid = (lo_b + hi_b + 1) >> 1;
                if (q_(&c, pb[mid], mid * HB) <= kk) lo_b = mid; else hi_b = mid - 1;
            }
            s = lo_b * HB;
            const int64_t e = s + HB < Vc ? s + HB : Vc;
            if (s < e) {
                blk_logits(xu, Wp, Wcs, VP, Vc, mv, hr[r], sh[r], s, e, v); vb = lo_b;
                int64_t P = pb[lo_b];
                for (int64_t j = s; j < e; j++) {
                    const int64_t d = m - v[j - lo_b * HB];
                    P += exp_cdf[d > 17407 ? 17407 : d];
                    if (q_(&c, P, j + 1) <= kk) s = j + 1; else break;
                }
            }
        }
        const int64_t a = s < 0 ? 0 : (s > Vc ? Vc : s), b = s + 1 < 0 ? 0 : (s + 1 > Vc ? Vc : s + 1);
        int64_t Plo, Phi;
        PRE_(a, Plo);
        PRE_(b, Phi);
#undef PRE_
        out[i * 3] = s; out[i * 3 + 1] = q_(&c, Plo, s); out[i * 3 + 2] = q_(&c, Phi, s + 1);
    }
    return 0;
}

int head_query(const int8_t *X8, int64_t nq, const int64_t *rows, const int8_t *Wp, const int32_t *Wcs, int64_t Vc,
               int64_t VP, const int64_t *mv, const int64_t *hr, const int64_t *sh, const int64_t *exp_cdf, const int64_t *M,
               const int64_t *PB, int64_t mode, const int64_t *key, const int64_t *dd, const int64_t *Lm, int64_t *out,
               int64_t nthreads) {
    PIN_ENTER
    const int rc = head_query_impl(X8, nq, rows, Wp, Wcs, Vc, VP, mv, hr, sh, exp_cdf, M, PB, mode, key, dd, Lm, out, nthreads);
    PIN_LEAVE
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------------
// step_native: every layer of a step in one call (layer_pre with the cache writes, attend, layer_post), x [R, dm] in place.
typedef struct {
    int8_t *K4; int32_t *KS; int8_t *V4; int64_t *kp8;
    int64_t NS, ring, sinks, Wr, hk;                        // cache layout (CCache: ring, sinks, Wr)
    const int64_t *wh; int64_t vsinks;                      // visibility: window per kv head, sinks (cpu.IV2CPU._wins)
} lcache_t;

static int step_native_impl(const layer_t *Ls, const lcache_t *Cs, int64_t nL, int64_t R, int64_t *x, int64_t *x2, const int64_t *rpos,
                const int64_t *rslot, const int64_t *U, const int64_t *idxp, int64_t T, int64_t nu, int64_t maxpos,
                const int64_t *cosT, const int64_t *sinT, const int64_t *sig, int64_t C1, int64_t C2, int64_t C3,
                int64_t OSH, int8_t *q8, int64_t *SH, int64_t *o, uint8_t *Xs, int32_t *qkv, uint8_t *A, int64_t *x1,
                uint8_t *X2, int32_t *h, uint8_t *d8, int64_t *e, int64_t *rw, int64_t *h64, int64_t nthreads) {
    int64_t NSm = 16, err = 0;
    for (int64_t l = 0; l < nL; l++) if (Cs[l].NS > NSm) NSm = Cs[l].NS;
    int32_t *Ysme = NULL; int8_t *Xpsme = NULL;
#if KERN_SME
    if (R >= SME_MIN_R) {                                   // Y [R32, max N], Xp [R32, max K]
        int64_t Nm = 0, Km = 0;
        for (int64_t l = 0; l < nL; l++) {
            const layer_t *L = Ls + l;
            const int64_t nq = (L->H + 2 * L->hk) * HD, ko = L->H * HD;
            if (nq > Nm) Nm = nq;
            if (2 * L->dff > Nm) Nm = 2 * L->dff;
            if (L->dm > Nm) Nm = L->dm;
            if (ko > Km) Km = ko;
            if (L->dm > Km) Km = L->dm;
            if (L->dblock && L->dff > Km) Km = L->dff;   // SME_DOWN packs d8 rows
        }
        const int64_t R32 = (R + 31) / 32 * 32;
        Ysme = malloc(sizeof(int32_t) * R32 * Nm); Xpsme = malloc(R32 * Km);
        if (!Ysme || !Xpsme) { free(Ysme); free(Xpsme); Ysme = NULL; Xpsme = NULL; }
    }
#endif
    {
        KTEAM(nthreads) {
            kt->Y = Ysme; kt->Xp = Xpsme;
            int32_t *s = malloc(sizeof(int32_t) * QB * NSm);  // attention scratch, once per step
            uint8_t *ph = malloc(QB * NSm), *pl = malloc(QB * NSm);
            const int ok = s && ph && pl;
            if (!ok) kerr_(kt);
            int64_t *xa = x, *xb = x2;
            for (int64_t l = 0; l < nL; l++) {
                const layer_t *L = Ls + l;
                const lcache_t *C = Cs + l;
                kt->Ln = l + 1 < nL ? L + 1 : NULL;
                const int hcf = HCF && T <= HCF_TMAX && att_nsub_(T, L->H, C->hk, nu, kt->nt) == 1;
                const struct hc_s hc = {L, qkv, rpos, rslot, cosT, sinT, q8, SH, C->K4, C->KS, C->V4, C->kp8, C->NS, C->ring,
                                        C->sinks, C->Wr};
                layer_pre_b(kt, L, R, xa, rpos, cosT, sinT, q8, SH, C->K4, C->KS, C->V4, C->kp8, rslot, C->NS, C->ring, C->sinks,
                            C->Wr, Xs, qkv, rw, hcf);
                int64_t NK = C->NS;
                if (!C->ring) { const int64_t nk = (maxpos + 16) / 16 * 16; if (nk < NK) NK = nk; }
                attend_b(kt, q8, SH, C->K4, C->KS, C->V4, C->kp8, U, idxp, rpos, C->wh, C->vsinks, L->H, C->hk, C->NS, NK, T,
                         nu, C1, C2, C3, OSH, o, s, ph, pl, ok, AQF ? A : NULL, L->ev, L->sa, C->ring, C->sinks, C->Wr,
                         hcf ? &hc : NULL);
KPROF(5)
#ifdef KERN_PROF
                if (kt->it == 0) katt[l] += kprof_last_;
#endif
                layer_post_b(kt, L, R, xa, xb, o, sig, A, x1, X2, h, d8, e, rw, h64, AQF);
                int64_t *t = xa; xa = xb; xb = t;
            }
            free(s); free(ph); free(pl);
        }
        err = ksh_.err;
    }
    free(Ysme); free(Xpsme);
    if (err) return -1;
    if (nL % 2) memcpy(x, x2, sizeof(int64_t) * R * Ls[0].dm);
    return 0;
}

int step_native(const layer_t *Ls, const lcache_t *Cs, int64_t nL, int64_t R, int64_t *x, int64_t *x2, const int64_t *rpos,
                const int64_t *rslot, const int64_t *U, const int64_t *idxp, int64_t T, int64_t nu, int64_t maxpos,
                const int64_t *cosT, const int64_t *sinT, const int64_t *sig, int64_t C1, int64_t C2, int64_t C3,
                int64_t OSH, int8_t *q8, int64_t *SH, int64_t *o, uint8_t *Xs, int32_t *qkv, uint8_t *A, int64_t *x1,
                uint8_t *X2, int32_t *h, uint8_t *d8, int64_t *e, int64_t *rw, int64_t *h64, int64_t nthreads) {
    PIN_ENTER
    const int rc = step_native_impl(Ls, Cs, nL, R, x, x2, rpos, rslot, U, idxp, T, nu, maxpos, cosT, sinT, sig, C1, C2, C3, OSH, q8, SH, o, Xs, qkv, A, x1, X2, h, d8, e, rw, h64, nthreads);
    PIN_LEAVE
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------------
// head_in: cpu.IV2CPU._head_in (iv2.IntV2M.norm8 with the final norm's gains G, then iv3's head row scale) for rows x
// [n, dm] -> X8 int8 [n, dm], hr, sh int64 [n]
int head_in(const int64_t *x, int64_t n, int64_t dm, const int64_t *G, int64_t mh, int64_t shh, int8_t *X8, int64_t *hr,
            int64_t *sh, int64_t nthreads) {
    KTEAM(nthreads) KFOR(r, n) {
        const int64_t *xr = x + r * dm;
        int64_t m = 0;
#pragma omp simd reduction(max : m)
        for (int64_t i = 0; i < dm; i++) { const int64_t a = xr[i] < 0 ? -xr[i] : xr[i]; m = a > m ? a : m; }
        int64_t s0 = blen_(m) - 18; if (s0 < 0) s0 = 0;
        int64_t ss = 0, M = 1;
#pragma omp simd reduction(+ : ss) reduction(max : M)
        for (int64_t i = 0; i < dm; i++) {
            const int64_t v = xr[i] >> s0, u = v * G[i], a = u < 0 ? -u : u;
            ss += v * v;
            M = a > M ? a : M;
        }
        const int64_t nn = isqrt_(ss) + 1;
        int8_t *o = X8 + r * dm;
#pragma omp simd
        for (int64_t i = 0; i < dm; i++) {
            const int64_t u = (xr[i] >> s0) * G[i], a = u < 0 ? -u : u, q = (a * 254 + M) / (2 * M);
            o[i] = (int8_t)(u < 0 ? -q : q);
        }
        const int64_t v = shl_(M, 16) / nn;
        int64_t rs0 = blen_(v) - 16; if (rs0 < 0) rs0 = 0;
        const int64_t hs = (v >> rs0) * mh;
        int64_t hb = blen_(hs) - 15; if (hb < 0) hb = 0;
        hr[r] = hs >> hb;
        sh[r] = shh - rs0 - hb;
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// A step's calls with their bookkeeping (cpu.IV2CPU.step_rows_np / head_cdf_np): the row grouping, the embedding and every
// layer in engine_step; the head's inputs, its passes and the key <-> column mapping in engine_head. The same integers as
// the separate entry points; the Python around those was 0.5 ms a step (small numpy / torch calls on caches the kernels
// just flushed), a fifth of a small unzip. engine_t: pointers that change only with the cache, vocabulary or capacity.
typedef struct {
    const layer_t *Ls; const lcache_t *Cs;
    int64_t nL, dm, slots, cap;                             // cap: rows the scratch holds
    const int8_t *Ew; const int64_t *Em; int64_t Esh;       // embed_rows
    const int64_t *cosT, *sinT, *sig;
    int64_t C1, C2, C3, OSH;
    int8_t *q8; int64_t *SH, *o; uint8_t *Xs; int32_t *qkv; uint8_t *A; int64_t *x1; uint8_t *X2; int32_t *h; uint8_t *d8;
    int64_t *e, *rw, *h64, *x2;
    int64_t *U, *idx, *mark;                                // [cap], [cap * TMAX], [slots] (step number of the slot's last run)
    int64_t tmax, stamp;
    const int64_t *Gf; int64_t mh, shh;                     // head_in
    int8_t *X8; int64_t *hr, *sh;                           // [cap, dm], [cap], [cap]
    const int8_t *Wp; const int32_t *Wcs; const int64_t *mv, *exp_cdf;
    int64_t Vc, VP, hrows, balance;                         // rows a head pass; balance: equal passes (else full ones first)
    int32_t *lg; int64_t *M, *PB;                           // [hrows, VP], [cap], [cap, nbk + 1]
    const int64_t *inv; const uint8_t *ok; const int64_t *cols; int64_t Vid;   // packed vocabulary (inv NULL: none)
    int64_t V, pbase;                                       // pairs without packing: ids >= pbase are columns V + id - pbase
    int64_t *kp, *dd, *Lm;                                  // [cap] (queries: at most one a row)
} engine_t;

// x [R, dm] out: the final residual. 1: not these rows (a slot in two runs, too many rows a slot, over cap): the caller's
// general path
int engine_step(engine_t *E, int64_t R, const int64_t *tok, const int64_t *slot, const int64_t *pos, int64_t *x, int64_t nthreads) {
    if (R < 1 || R > E->cap) return 1;
    int64_t nu = 0, T = 1, run = 0, maxpos = 0;
    const int64_t st = ++E->stamp;
    for (int64_t r = 0; r < R; r++) {
        if (slot[r] < 0 || slot[r] >= E->slots) return 1;
        if (r == 0 || slot[r] != slot[r - 1]) {
            if (E->mark[slot[r]] == st) return 1;
            E->mark[slot[r]] = st;
            E->U[nu++] = slot[r]; run = 0;
        }
        if (++run > T) T = run;
        if (pos[r] > maxpos) maxpos = pos[r];
    }
    if (T > E->tmax) return 1;
    for (int64_t i = 0; i < nu * T; i++) E->idx[i] = -1;
    for (int64_t r = 0, u = -1, j = 0; r < R; r++) {
        if (r == 0 || slot[r] != slot[r - 1]) { u++; j = 0; }
        E->idx[u * T + j++] = r;
    }
    PIN_ENTER
    int rc = embed_rows(tok, R, E->Ew, E->Em, E->dm, E->Esh, x, nthreads);
    if (!rc)
        rc = step_native_impl(E->Ls, E->Cs, E->nL, R, x, E->x2, pos, slot, E->U, E->idx, T, nu, maxpos, E->cosT, E->sinT, E->sig,
                              E->C1, E->C2, E->C3, E->OSH, E->q8, E->SH, E->o, E->Xs, E->qkv, E->A, E->x1, E->X2, E->h, E->d8,
                              E->e, E->rw, E->h64, nthreads);
    PIN_LEAVE
    return rc ? -1 : 0;
}

// x: engine_step's output (its R rows), or NULL: the rows of the last call. n queries: rows, key, mode as head_query with
// token ids for columns; dl [n, 2] (packed draft column, weight) or NULL -> out [n, 3] (id, cdf(s), cdf(s + 1))
int engine_head(engine_t *E, const int64_t *x, int64_t R, int64_t n, const int64_t *key, int64_t mode, const int64_t *rows,
                const int64_t *dl, int64_t *out, int64_t nthreads) {
    if (n > E->cap || R > E->cap) return -1;
    int rc = 0;
    const int64_t nbk = (E->Vc + HB - 1) / HB;
    PIN_ENTER
    if (x) {
        head_in(x, R, E->dm, E->Gf, E->mh, E->shh, E->X8, E->hr, E->sh, nthreads);
        int64_t B = E->hrows;
        if (E->balance) { const int64_t np = (R + B - 1) / B; B = (R + np - 1) / np; }
        for (int64_t i = 0; i < R && !rc; i += B)
            rc = head_prep_impl(E->X8 + i * E->dm, R - i < B ? R - i : B, E->Wp, E->Wcs, E->Vc, E->VP, E->mv, E->hr + i, E->sh + i,
                                E->exp_cdf, E->lg, E->M + i, E->PB + i * (nbk + 1), nthreads);
    }
    if (!rc) {
        for (int64_t i = 0; i < n; i++) {
            const int64_t k = key[i];
            if (mode != 1) E->kp[i] = k;
            else if (E->inv) E->kp[i] = E->inv[k < 0 ? 0 : (k > E->Vid ? E->Vid : k)];
            else E->kp[i] = E->pbase >= 0 && k >= E->pbase ? E->V + k - E->pbase : k;
            E->dd[i] = dl ? dl[2 * i] : -1;
            E->Lm[i] = dl && dl[2 * i] >= 0 ? dl[2 * i + 1] : 0;
        }
        rc = head_query_impl(E->X8, n, rows, E->Wp, E->Wcs, E->Vc, E->VP, E->mv, E->hr, E->sh, E->exp_cdf, E->M, E->PB, mode, E->kp,
                             E->dd, E->Lm, out, nthreads);
    }
    PIN_LEAVE
    if (rc) return -1;
    for (int64_t i = 0; i < n; i++) {
        int64_t *o = out + 3 * i;
        if (mode == 1) {
            const int64_t k = key[i];
            o[0] = k;
            if (E->inv && !E->ok[k < 0 ? 0 : (k > E->Vid ? E->Vid : k)]) o[2] = o[1];
        } else if (E->inv) o[0] = E->cols[o[0]];
        else if (E->pbase >= 0 && o[0] >= E->V) o[0] = o[0] - E->V + E->pbase;
    }
    return 0;
}
