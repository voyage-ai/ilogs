// Part of every builder program: errors end it with a message (core/ends.hpp)
#include "core/ends.hpp"
static const bool set = [] {
    std::set_terminate(ilogs_search::say_exception);
    ilogs_search::explain_bus_errors();
    return true;
}();
