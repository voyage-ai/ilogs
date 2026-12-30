// How a program of ilogs ends when it cannot go on: with a line that says why, and not only with a signal
#pragma once
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <exception>

namespace ilogs_search {

// The path of the file that is mapped at an address, or null. line: room for it. Uses nothing that a signal handler
// may not
static inline const char* file_at(const void* address, char (&line)[4400]) {
    const unsigned long at = (unsigned long)address;
    const char* found = nullptr;
    size_t n = 0;
    const int fd = open("/proc/self/maps", O_RDONLY);
    for (char c; !found && fd >= 0 && read(fd, &c, 1) == 1;) {  // "from-to rights offset device inode path"
        if (c != '\n') {
            if (n < sizeof line - 1)
                line[n++] = c;
            continue;
        }
        line[n] = 0;
        n = 0;
        unsigned long v[2] = {};
        const char* p = line;
        for (auto& x : v)
            for (; *p && *p != '-' && *p != ' ' ? true : (p += *p != 0, false); p++)
                x = x << 4 | (unsigned long)(*p <= '9' ? *p - '0' : *p - 'a' + 10);
        if (at < v[0] || at >= v[1])
            continue;
        found = strchr(p, '/');
        break;
    }
    if (fd >= 0)
        close(fd);
    return found;
}
// A mapped file whose bytes the disk cannot give any more, or that was cut off while it was open, ends a process with
// SIGBUS. This names the file first
static void say_bus_error(int, siginfo_t* info, void*) {
    const auto text = [](const char* s) { [[maybe_unused]] const ssize_t r = write(2, s, strlen(s)); };
    char line[4400];
    if (const char* path = file_at(info->si_addr, line)) {
        text("ilogs: the disk cannot read ");
        text(path);
        text(", or the file was cut off while it was open (ilogs_check says more)\n");
    }
    raise(SIGBUS);  // as without this, when the handler returns (SA_RESETHAND)
}
static inline void explain_bus_errors() {
    struct sigaction was, a = {};
    if (sigaction(SIGBUS, nullptr, &was) || was.sa_handler != SIG_DFL)
        return;  // the program has its own
    a.sa_sigaction = say_bus_error;
    a.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGBUS, &a, nullptr);
}

// An exception that nobody catches, in a program of its own: what it says, and exit code 1
[[noreturn]] static void say_exception() {
    try {
        if (std::current_exception())
            std::rethrow_exception(std::current_exception());
        fprintf(stderr, "ended by an error\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
    } catch (...) {
        fprintf(stderr, "ended by an unknown error\n");
    }
    _exit(1);
}

}  // namespace ilogs_search
