// Every value that the environment can change, in one place.
//   Switches: the ILOGS_* variables. Read once, when the first query needs them. They exist for the tests (force a
//             route that the planner would rarely take, make small indexes behave like large ones) and for
//             measurements; the defaults are what users get.
//   Params:   the variables of the text index, which tests and benchmarks also change while the process runs
//             (ilogs_search.set_param in Python).
// Parameters of the builder programs (ROWS_EVERY, SET_TOP, ..) are read by the program that uses them.
#pragma once
#include "core/types.hpp"

namespace ilogs_search {

struct Switches {
    // ILOGS_PLAN=N: the planner takes route N wherever it has a choice (tools/modes.sh lists the values that the
    // tests run); plan_forced also turns off shortcuts that would hide the forced route
    bool plan_forced = is_set("ILOGS_PLAN");
    int plan = (int)number("ILOGS_PLAN", 0);
    // ILOGS_EXACT=0 or 1: counts never or always from the stored sets and classes (-1: the planner decides)
    int exact = (int)number("ILOGS_EXACT", -1);
    // ILOGS_SMALL: thresholds that depend on the amount of work are as on a large index, so that a small test index
    // takes the parallel and batched routes
    bool small = is_set("ILOGS_SMALL");
    // ILOGS_TRACE: the steps of a query with their times, on stderr
    bool trace = is_set("ILOGS_TRACE");
    // without one optional index file, as if it had not been built
    bool no_rows = is_set("ILOGS_NOROWS");
    bool no_starts = is_set("ILOGS_NOSTARTS");
    bool no_near = is_set("ILOGS_NONEAR");
    bool no_route = is_set("ILOGS_NOROUTE");
    bool no_ranks = is_set("ILOGS_NORANKS");
    bool no_peaks = is_set("ILOGS_NOPEAKS");
    bool no_shelf = is_set("ILOGS_NOSHELF");
    // ILOGS_TEXT_ONLY: a segment is opened with its events only (text, metadata and where they start), for the
    // builders that read nothing else: add.py runs them while the suffixes are still being sorted
    bool text_only = is_set("ILOGS_TEXT_ONLY");
    // ILOGS_RX=N: how regular expressions run (1 to 3: one engine only; 4: parsed by search.py, not in C++)
    int rx = (int)number("ILOGS_RX", 0);
    // ILOGS_SHAPES=1 or 2: the shapes of words (shapes.bin) never, or for every expression they fit (0: the planner);
    // 3: for every count that the longest runs help with (runs_decide), whatever they leave to read
    int shapes = (int)number("ILOGS_SHAPES", 0);
    // ILOGS_NOSCAN: no table of the places where a match of an expression can start
    bool no_scan = is_set("ILOGS_NOSCAN");
    // ILOGS_SCAN=1 or 2, for tests: that table always, or in turns with the automaton (0: where it is measured to be
    // faster, so that a fault of one of the two shows at random)
    int scan = (int)number("ILOGS_SCAN", 0);
    // ILOGS_GAPS=0, 1 or 2: expressions 64 places at a time (gaps.hpp) never, where a repeat with a large count makes
    // many states, or always where it can
    int gaps = (int)number("ILOGS_GAPS", 1);
    // ILOGS_REGEX_STEPS, ILOGS_REGEX_MOST: the steps that one event, and that all events of a search, may take for what
    // the automata cannot decide (pcre.hpp; 0: the default)
    u64 regex_steps = number("ILOGS_REGEX_STEPS", 0);
    u64 regex_most = number("ILOGS_REGEX_MOST", 0);
    // ILOGS_RX_EXACT=0, 1 or 2: what the automata cannot decide is decided by PCRE2 only, by exact.hpp where PCRE2 does
    // not know after a few steps (the default), or by exact.hpp alone
    int rx_exact = (int)number("ILOGS_RX_EXACT", 1);
    // ILOGS_RX_STEPS: budget of steps for the rows of an expression (0: the default of the planner)
    u64 rx_steps = number("ILOGS_RX_STEPS", 0);
    // ILOGS_RX_WAY=1..4: one way to read an event for pieces with gaps (0: the cheapest)
    int rx_way = (int)number("ILOGS_RX_WAY", 0);
    // typos: rows and steps after which the search gives up one route for another; steps before other threads help
    bool typo_rows_set = is_set("ILOGS_TYPO_ROWS");
    u64 typo_rows = number("ILOGS_TYPO_ROWS", 4000);
    u64 typo_steps = number("ILOGS_TYPO_STEPS", 4000000);
    // ILOGS_TYPO_WAY: strings with typos, or in any case, are always found step by step in the text index
    bool typo_way = is_set("ILOGS_TYPO_WAY");
    u64 typo_split = number("ILOGS_TYPO_SPLIT", 600);
    // ranking: words that are not stored always from ranges of rows; helper threads always
    bool rank_rows = is_set("ILOGS_RANK_ROWS");
    bool rank_par = is_set("ILOGS_RANK_PAR");
    // ILOGS_RANK_READ: these words are always counted in the texts (1) or never where rows can do it (0)
    int rank_read = (int)number("ILOGS_RANK_READ", -1);
    // ILOGS_SPIN: seconds a helper thread stays awake for more work (crew.hpp)
    double spin = is_set("ILOGS_SPIN") ? atof(getenv("ILOGS_SPIN")) : 2e-4;
    // ILOGS_WARM=0: no memory is taken ahead when an index is opened (scratch.hpp)
    bool warm = number("ILOGS_WARM", 1) != 0;
    // ILOGS_CACHE=0: compiled filters are not kept between queries (cache.hpp)
    bool cache = number("ILOGS_CACHE", 1) != 0;
    // ILOGS_COPY: index files are copied into memory of the process instead of mapped (files.hpp)
    bool copy = is_set("ILOGS_COPY");
    // ILOGS_COMPARE_AGAIN: seconds after which a page from a disk that was compared with its checksum is compared again
    // when it is used (disk.hpp); a multiple of 8
    u64 compare_again = (u64)number("ILOGS_COMPARE_AGAIN", 600);
    // ILOGS_PCRE2: path of libpcre2-8.so, for expressions that are not regular
    const char* pcre2 = getenv("ILOGS_PCRE2");

    static bool is_set(const char* name) { return getenv(name) != nullptr; }
    static long long number(const char* name, long long otherwise) {
        const char* v = getenv(name);
        return v ? atoll(v) : otherwise;
    }
};

static inline const Switches& switches() {
    static const Switches s;
    return s;
}

struct Params {
    // bytes a range of at most 4 rows must survive before the rest of the pattern is compared in the text
    u32 early_delay = (u32)Switches::number("ILOGS_EARLY_DELAY", 4);
    // snippets: rows with a position sample are taken first, among this many rows of the range (0: the first rows)
    u64 snip_scan = (u64)Switches::number("ILOGS_SNIP_SCAN", 0);
    // q8.bin, the tree of common strings and the anchor table are used (0: off). tree = 2: only for long strings
    u32 q8 = (u32)Switches::number("ILOGS_Q8", 1);
    u32 tree = (u32)Switches::number("ILOGS_HT", 1);
    u32 anchors = (u32)Switches::number("ILOGS_AN", 1);
    // anchors: bytes of the pattern searched for anchors first; at most this many candidates are checked before the
    // tree is asked
    u32 anchor_bytes = (u32)Switches::number("ILOGS_AN_BYTES", 64);
    u32 anchor_few = (u32)Switches::number("ILOGS_AN_FEW", 64);
    // groups of rows that walk to their text positions together
    u32 locate_groups = (u32)Switches::number("ILOGS_LOC_G", 32);
    // threads for the events after the 10th, and per query over segments
    u32 event_threads = (u32)Switches::number("ILOGS_EV_THREADS", 1);
    u32 segment_threads = (u32)Switches::number("ILOGS_SEG_THREADS", 1);
    // threads of one count over many segments (count_il)
    int count_threads = (int)Switches::number("ILOGS_IL_THREADS", 32);
    // tests: events of a string 1: always read back from the newest row, 2: always from all rows
    u32 event_plan = 0;
    // seconds the engine took for the last count_many or count_batch, without conversions
    double last_seconds = 0;
    // the last lookup in the anchor table (tests, one thread): 0 none, 1 answered, 2 too many candidates; how many
    u32 last_state = 0;
    u64 last_candidates = 0;
};
inline Params g_params;

}  // namespace ilogs_search
