// The time estimates that decide between two ways to the same answer, in one place. They are measured on the
// 50 GB index in memory (nanoseconds unless the name says otherwise) and only steer: every way is exact.
// Each constant keeps the type of the arithmetic it is used in.
#pragma once
#include "core/disk.hpp"
#include "core/switches.hpp"

namespace ilogs_search::cost {

// ---- one string: step back in the text index, or read the events of the rows found so far
constexpr u64 STEP_NS = 500;              // one step back of a range of rows: two waits for memory
constexpr u64 TO_EVENTS_NS = 700;         // once, for leaving the text index for the events
constexpr u64 ROW_EVENT_NS = 250;         // per row: its event from rows.bin
constexpr double EVENT_OPEN_NS = 150;     // per different event: the first lines of its text
constexpr double SCAN_BYTES_PER_NS = 12;  // bytes of an event that are compared per ns
constexpr double BIG_EVENT_NS = 2500;     // an event over BIG_EVENT bytes with lists of 3 bytes: only parts are read
constexpr u64 BIG_EVENT = 12288;          // bytes
// the same with the files on a disk: a step is a wait of 80 us and 3 pages of 5 us, the events of the rows are 4 waits
struct RowsOrSteps {
    u64 step, to_events, row_event;
    double event_open;
};
static inline const RowsOrSteps& rows_or_steps() {
    static constexpr RowsOrSteps memory{STEP_NS, TO_EVENTS_NS, ROW_EVENT_NS, EVENT_OPEN_NS},
        disk{95000, 360000, 5000, 5000};
    return g_on_disk ? disk : memory;
}
// on a disk, a string that listed.bin does not have: the rows that are few enough at once, the most whose events are
// read, and the most pages of all their texts (2 MB: a local or remote disk reads them in less time than a wait takes)
constexpr u64 LISTED_FEW_ROWS = 64, LISTED_MOST_ROWS = 256, LISTED_MOST_PAGES = 512;
constexpr u64 FEW_ROWS = 256;      // more rows than this are never turned into events during a search
constexpr u64 FEW_ROWS_LONG = 32;  // the same when the anchor table finds long strings first
constexpr u64 LONG_PATTERN = 44;   // from this length on a string is looked up by its rarest part

// ---- a long string through the anchor table: candidates that are compared with the text before the search goes
// back to the text index instead. A step back costs about 600 ns, a comparison 40 and 10 per line of 64 bytes
static inline u64 anchor_checks_or_steps(u64 m) {
    return std::max<u64>(g_params.anchor_few, (m - 24) * 600 / (40 + m / 6));
}
// the same for callers that count only: 30 candidates per 12 bytes of the string
static inline u64 anchor_checks(u64 m) {
    return std::max<u64>(g_params.anchor_few, m * 30 / 12);
}

// ---- rows to events (sets.hpp), in seconds on one thread
constexpr double LOOKUP_S = 1e-6;         // any lookup
constexpr double STORED_EVENT_S = 2e-8;   // per event of a stored set
constexpr double STORED_MOST_S = 1.2e-3;  // a stored set never takes longer
constexpr double ROW_READ_S = 5e-9;       // per row with rows.bin
constexpr double ROW_LOOK_S = 4e-9;       // per row that is only tested for being of a wanted event
constexpr double ROW_WALK_S = 8e-7;       // per row without it: a walk to a stored position
constexpr double ORDER_EVENT_S = 1e-7;    // to see that an event holds pieces in this order: per event
constexpr double ORDER_BYTE_S = 6e-11;    // and byte of it up to there (the lists leave out half of them)

constexpr u64 ZONES_ONE_THREAD = 512;  // counting: fewer zones times sets than this on one thread,
constexpr u64 ZONES_PER_THREAD = 128;  // else so many for each

// ---- the newest events with several strings (query/routes/meet.hpp)
constexpr double MEET_FIRST_S = 1e-5;    // the first stretch of events of the rarest string; then 4 times as long
constexpr u64 MEET_ALL_ROWS = 1024;      // up to so many rows of the rarest string: all its events at once
constexpr u32 MEET_MISSES = 2;           // texts are read while no more than this and twice the matches so far
constexpr double MEET_TEXT_S = 5e-7;     // to look for a string in the text of an event,
constexpr double MEET_BYTE_S = 1e-10;    // and per byte of it
constexpr double MEET_NEXT_S = 3e-8;     // each further string of a choice in the same text, now in the cache,
constexpr double MEET_NEXT_BYTE_S = 2e-11;  // and per byte of it
constexpr u64 MEET_LISTS = 24;           // from so many events on the lists of 3 bytes choose what is read,
constexpr double MEET_LISTS_S = 1e-5;    // after this long what they save is known better than guessed
constexpr double MEET_OPEN_S = 8e-6;     // reading that is over sooner: without a look at the rows of the string
constexpr u64 MEET_THREADS = 2048;       // from so many events on, on all threads
constexpr double MEET_THREADS_S = 4e-4;  // stored sets: after that long all threads go on, by sets of events
constexpr double MEET_LONG_S = 1.5e-3;   // the same for rows

// ---- one typo (query/edits.hpp, query/routes/typos.hpp)
constexpr double TYPO_STEP_S = 1e-7;    // one step back of one of many strings side by side
constexpr double TYPO_NEWEST_S = 2e-5;  // the least time for the newest events first: to start takes half of it

// ---- ranking by words (rank.hpp)
constexpr double RANK_ROW_S = 6e-9;        // per row of a phrase whose events are read from rows.bin
constexpr double RANK_WALK_ROW_S = 1e-6;    // without rows.bin: a walk to a stored place, at least
constexpr double RANK_READ_BYTE_S = 3e-10;  // per byte when a string is counted in all texts instead,
constexpr double RANK_READ_DISK_S = 2e-9;   // and from a disk
constexpr double RANK_ROWS_MOST_S = 1e-2;  // phrases that take longer are compared with the text of the candidates
constexpr double RANK_FEW_PASS = 0.005;  // share of the events: when fewer pass the filter, all of them are found first
constexpr double RANK_FEW_PASS_MOST = 5000;  // but at most this many: finding more takes longer than the ranking
constexpr double RANK_PARALLEL_S = 1e-4;     // scoring that took longer so far goes on with more threads

// ---- the highest score first (query/answers/scored.hpp, Runner::ranked): the time of each way, in seconds
constexpr double SCORE_FILTER_TEST_S = 1.5e-8;    // per event that is tested against the filter
constexpr double SCORE_ROW_S = 8e-9;              // all rows of the driving clause: per row with rows.bin,
constexpr double SCORE_ROW_WALK_S = 7e-7;         // without it
constexpr u64 SCORE_ROWS_SHARED = 100000;         // more rows than this are shared by the threads
constexpr double SCORE_ZONE_EVENT_S = 3e-10;      // the lists of all events: per event of the range
constexpr double SCORE_PASSING_S = 1e-8;          // all events that pass the filter: per such event,
constexpr double SCORE_FILTER_ZONE_S = 4e-7;      // per zone that is looked at,
constexpr double SCORE_TEXT_S = 1e-6;             // per event whose text is read, or
constexpr double SCORE_FILTER_ROW_S = 6e-9;       // per row of the driving clause, whichever is less
constexpr double SCORE_BEST_EVENT_S = 1e-8;       // the best events in the order of their scores: per event,
constexpr double SCORE_BEST_EVENT_ROWS_S = 2e-9;  // with a driving clause
constexpr double SCORE_BEST_LEAST_S = 5e-5;       // that way gets at least this long
constexpr double SCORE_BEST_WORDS_S = 1e-2;       // the stored best of all events: so long with a text condition,
constexpr double SCORE_BEST_S = 1;                // and without
constexpr double SCORE_RX_ROWS_S = 1e-3;          // an expression: when its rows take longer, all its matches are
constexpr u64 SCORE_RX_DRIVE_STEPS = 20000;       // looked for with so many steps
constexpr u64 SCORE_LISTS_ROWS = 4000;            // the lists are used from so many matches of the driving clause
constexpr u64 SCORE_RARE_ROWS = 200000;           // up to so many matches all their events are scored

// ---- the stages of a query (query/run.hpp). Counts are matches of the driving clause unless said otherwise
constexpr int PLAIN_DELETED = 20000;     // a query stays "plain" with at most so many deleted events,
constexpr int PLAIN_DELETED_SETS = 256;  // or so many when the stored sets count
constexpr int BRIEF_MATCHES = 64;        // a filter that leaves fewer than BRIEF_ZONES zones of the lists and more
constexpr int BRIEF_ZONES = 4;           // matches than this: only the lists,
constexpr double BRIEF_MATCH_S = 1e-7;   // unless the sets take less than this per match that it leaves,
constexpr double SETS_LEAST_S = 5e-6;    // and for the newest this long before the first string
// few matches: all their events are tested, up to
constexpr double RARE_COUNT = 4096;          // for a count without sets
constexpr double RARE_SETS_ALONE = 512;      // with sets, one clause
constexpr double RARE_SETS = 128;            // with sets, further conditions
constexpr double RARE_ROWS = 1024;           // for the newest, with rows.bin
constexpr double RARE_ROWS_FILTERED = 128;   // the same under a filter: divided by the share of events that pass
constexpr double RARE_ON_DISK = 4095;        // on a disk: more have a full record (record.hpp)
constexpr double RARE_LEFT_ON_DISK = 16384;  // the same for the newest, when the stored ones are not enough
constexpr double RARE_LOCATE = 256;          // without rows.bin
constexpr int STORED_RARE_MATCHES = 8192;    // the stored newest are used when the rare strings have at most so many
constexpr int STORED_LONG_TEXT = 327680;     // bytes: a longer event is left to the lists when it has to be read,
constexpr int STORED_LONG_TEXT_CLAUSES = 32768;  // with several clauses
// the newest in turns between the lists and the rows
constexpr int TURNS_ROWS = 4000;              // at most so many rows are all turned into events first,
constexpr int TURNS_ROWS_RX = 20000;          // for an expression
constexpr double TURNS_ROW_S = 1e-6;          // for so long per row: their events can be long,
constexpr double TURNS_FIRST_S = 5e-4;        // the first budget of a turn,
constexpr double TURNS_FIRST_ALONE_S = 6e-5;  // for one clause with rows.bin
constexpr double PROVE_AFTER_S = 1.5e-2;      // per string of the lists: after so long the lists are proved exact
constexpr double BACK_FIRST_BYTES = 1e6;      // reading back: the first budget per thread,
constexpr double BACK_BYTE_S = 5e-10;         // and what a byte of it is worth for the rows
// every match
constexpr double COUNT_ROW_S = 5e-7;             // per row without rows.bin,
constexpr double COUNT_ROW_RX_S = 8e-7;          // of an expression
constexpr double COUNT_FIELDS_EVENT_S = 2e-9;    // per event that passes the filter when no text is read
constexpr double COUNT_READ_EVENT_S = 1.5e-7;    // per event and string when its text is read
constexpr double RX_BYTES_PER_S = 6e9;           // an automaton over the text,
constexpr double RX_BEHIND_BYTES_PER_S = 1.5e9;  // with a lookbehind
constexpr double COUNT_ROWS_QUICK_S = 5e-3;      // rows that take less are not compared with the lists,
constexpr double COUNT_ROWS_QUICK_RX_S = 2e-3;   // for an expression
constexpr double COUNT_RX_EVENT_S = 3e-6;        // per event of the rows that is read
constexpr double COUNT_SET_EVENT_S = 2e-8;       // per event of the rows that needs no reading
constexpr double PROVE_PER_STRING_S = 3e-2;      // rows that take longer per string: the lists are proved exact first
constexpr double LIST_ENTRY_S = 5e-7;            // per entry of a list
constexpr double LISTS_PER_STRING_S = 1e-2;      // fixed part of counting through the lists, per string
// an expression through its rows
constexpr int RX_RARE_PIECE = 32;               // so few matches of its rarest piece: read them all
constexpr double RX_SHAPES_S = .1;              // to find the shapes, on one thread
constexpr double RX_SHAPES_DISK_S = 5;          // the same when their files come from a disk
constexpr double RX_RANK_COUNT_S = 4e-3;        // the highest scores: the plan of a count is made after so long
constexpr double RX_ALL_ROWS_S = 3e-2;          // its plan of all rows, when a short one did not reach its end
constexpr double RX_COUNT_READS = .2;           // of the time for reading events as a whole: what a count needs
constexpr double RX_COUNT_LEAST_S = 4e-3;       // to open the sets of a count, which its plan leaves out
constexpr double RX_COUNT_LEAST_DISK_S = 4e-2;  // the same from a disk
constexpr double RX_COUNT_LONG_S = .1;          // a count that takes longer is estimated too high
constexpr double RX_NEW_SHARE = .5;             // the way of a count: of the time of the older ways
constexpr double RX_TRY_SHARE = .125;  // a way that is mostly in vain: the same (the order by time; rows of long texts)
constexpr double RX_SHAPES_READING_S = 5e-3;  // the shapes of words are tried when reading would take longer
constexpr int RX_COUNT_STEPS = 3000;          // steps of the cover per thread for a count, and
constexpr int RX_COUNT_FOLLOW = 1500;         // for following its strings
constexpr double ROW_FOLLOW_S = 7e-8;         // per open row that is followed in the index,
constexpr double EVENT_READ_S = 1e-7;         // per event that is read instead
constexpr double EVENT_LEFT_S = 4e-7;         // per event that may match and is read
constexpr double ROW_OPEN_S = 1.2e-7;         // per row that is followed until it is known to be of a match
constexpr double RX_READ_EVENT_S = 2.5e-7;    // to read an event by its pieces, and
constexpr double RX_READ_BYTE_S = 4.5e-10;    // per byte of it
constexpr double RX_DEEP_READ_S = 2.5e-10;    // per byte of long texts to read, at best. Before that, the rows of all
constexpr double RX_DEEP_LEAST_S = 4e-3;      // matches are looked for when it takes longer than this,
constexpr double RX_DEEP_ROW_S = 5e-7;        // and per row that is then followed on its own
constexpr double RX_DEEP_ROW_DISK_S = 1e-4;   // from a disk: one read
constexpr double RX_FOLLOW_MOST_S = 5e-3;     // for so long rows that need their places (100 us each) are followed
constexpr double RX_LARGEST_LEAST_S = .11;    // the strings with the most rows first: when reading would take longer
constexpr u64 MANY_ROWS = 1500000;            // more rows of one piece than this are no short list of events
constexpr int RX_NEWEST_STEPS = 1000;         // the same for the newest,
constexpr int RX_NEWEST_FOLLOW = 600;
constexpr double RX_NEWEST_LIMIT_S = 8e-4;   // with this much time
constexpr double RX_NO_ROWS_MOST_S = 1e-3;   // without rows.bin and sets.bin a plan that costs more is dropped
constexpr double RX_RANGE_OPEN_S = 2e-7;     // per range of rows and
constexpr double RX_ROW_OPEN_S = 3e-12;      // per row, to open them all
constexpr double RX_ALL_ROWS_MOST_S = 5e-4;  // all rows are opened when that takes less
constexpr int RX_DRIVE_STEPS = 1200;         // steps to find the rows of an expression that has no plan yet,
constexpr int RX_DRIVE_STEPS_COUNT = 20000;  // for a count

// ---- threads: waking the others takes longer than work of less than this many seconds
constexpr double ONE_THREAD_S = 3e-4;

}  // namespace ilogs_search::cost
