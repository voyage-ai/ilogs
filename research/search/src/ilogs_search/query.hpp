// Queries over events: conditions on their text (every clause must hold; a clause is one of several strings), strings
// that must not occur, a regular expression, and a filter on their fields (cols.bin, fields.py). Results: the newest k
// events, on request the exact number of events and their numbers per value of a field. One plan for all: the clause
// with the fewest matches (known exactly in microseconds) leads to candidate events, everything else is checked on
// those. Where the better way depends on where the matches lie, two ways take turns with growing budgets, so the time
// stays within a small factor of the better one.
#pragma once
#include "query/ask.hpp"
#include "index/fields.hpp"
#include "index/peaks.hpp"
#include "query/filter.hpp"
#include "query/runner.hpp"
#include "query/routes/rows.hpp"
#include "query/routes/lists.hpp"
#include "query/answers/counts.hpp"
#include "query/answers/scored.hpp"
#include "query/regex/known.hpp"
#include "query/regex/longest.hpp"
#include "query/regex/order.hpp"
#include "query/regex/texts.hpp"
#include "query/regex/rows.hpp"
#include "query/run.hpp"
#include "query/routes/typos.hpp"
#include "query/regex/looks.hpp"
#include "query/regex/best.hpp"
#include "query/regex/turns.hpp"
#include "query/rank.hpp"
#include "query/terms.hpp"
#include "query/variants.hpp"
