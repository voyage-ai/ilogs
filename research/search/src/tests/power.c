// For test_power.py: writes down what a process brings to the disk (LD_PRELOAD). A line per call, into POWER_LOG:
//   F size mtime path   fsync of a file       D time path   fsync of a folder       R time from to   rename
//   B time from to      a rename begins: when the process is killed before its R it has happened if `from` is gone
// Before a rename over state.json the old one is kept as state.json.was: it may come back when the folder is not
// brought to the disk.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static void say(const char* line, int n) {
    static int fd = -1;
    const char* p = getenv("POWER_LOG");
    if (fd < 0 && p) {
        fd = open(p, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
        if (fd >= 0 && write(fd, "\n", 1) != 1)  // the last process may have been killed in the middle of a line
            abort();
    }
    if (fd >= 0 && write(fd, line, n) != n)
        abort();
}
static long long clock_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}
int fsync(int fd) {
    static int (*real)(int);
    if (!real)
        real = (int (*)(int))dlsym(RTLD_NEXT, "fsync");
    char name[64], path[PATH_MAX], line[PATH_MAX + 100];
    struct stat a, b;
    fstat(fd, &a);
    const long long t = clock_now();
    const int r = real(fd);
    fstat(fd, &b);
    snprintf(name, sizeof name, "/proc/self/fd/%d", fd);
    const ssize_t n = readlink(name, path, sizeof path - 1);
    if (r || n < 0)
        return r;
    path[n] = 0;
    if (S_ISDIR(a.st_mode))
        say(line, snprintf(line, sizeof line, "D %lld %s\n", t, path));
    else if (a.st_mtim.tv_nsec == b.st_mtim.tv_nsec)
        say(line, snprintf(line, sizeof line, "F %lld %lld %s\n", (long long)a.st_size,
                           a.st_mtim.tv_sec * 1000000000LL + a.st_mtim.tv_nsec, path));
    return r;
}
int rename(const char* from, const char* to) {
    static int (*real)(const char*, const char*);
    if (!real)
        real = (int (*)(const char*, const char*))dlsym(RTLD_NEXT, "rename");
    char was[PATH_MAX], a[PATH_MAX], b[PATH_MAX], line[3 * PATH_MAX];
    const size_t n = strlen(to);
    if (n > 10 && !strcmp(to + n - 10, "state.json")) {
        snprintf(was, sizeof was, "%s.was", to);
        unlink(was);
        link(to, was);
    }
    if (!realpath(from, a))
        a[0] = 0;
    char folder[PATH_MAX];
    snprintf(folder, sizeof folder, "%s", to);
    char* const name = strrchr(folder, '/');
    if (a[0] && name) {
        *name = 0;
        if (realpath(folder, b))
            say(line, snprintf(line, sizeof line, "B %lld %s %s/%s\n", clock_now(), a, b, name + 1));
    }
    const int r = real(from, to);
    const char* const slow = getenv("POWER_SLOW");  // ms: for a test of the test, makes a kill here likely
    if (slow)
        usleep(1000 * atoi(slow));
    if (!r && realpath(to, b))
        say(line, snprintf(line, sizeof line, "R %lld %s %s\n", clock_now(), a, b));
    return r;
}
