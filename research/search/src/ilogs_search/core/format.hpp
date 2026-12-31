// The number of the format of an index, all its files together. A build writes it into hdr.bin of the segment and with
// the checksums (sums.hpp), and an index with another number is not opened: its files would be refused one by one with
// words that help nobody, or be read wrongly.
//
// One more with every change after which this code would read the files of an older index wrongly or not at all, or an
// older program the new files (tests/test_format.py fails if a file got a new magic number and the format did not)
#pragma once
#include "core/types.hpp"

namespace ilogs_search {

// Formats 3 and 4 were used by development builds with different BWT and anchor layouts.
constexpr u32 FORMAT = 5;

// throws if what is at `path` has another number; 0: none, as before there was one
static inline void same_format(const std::string& path, u32 format) {
    if (format == FORMAT)
        return;
    const std::string of = format ? "format " + std::to_string(format) : "an older format, without a number";
    throw std::runtime_error(path + " was built by another version of ilogs: it has " + of +
                             ", and this version reads " + "format " + std::to_string(FORMAT) +
                             ". Build it again from its logs with " +
                             "ilogs_search/builders/add.py, or use the version that built it");
}

}  // namespace ilogs_search
