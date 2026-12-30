// LD_PRELOAD: makes the disk of a test bad, by the environment. PATHs are parts of a file's path.
// SHIM_SLOW=PATH      fsync/fdatasync of it takes 1 s
// SHIM_BAD=PATH       fsync/fdatasync of it fails with EIO, always
// SHIM_BAD_ONCE=PATH  fdatasync only, and once for all processes (as Linux does: an error is reported once); the file named
//                     by SHIM_MARK remembers it
// SHIM_FULL=PATH      write/writev/pwrite/fwrite's write to it fails with ENOSPC
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>
static int is(int fd, const char* env) {
    const char* w = getenv(env);
    if (!w || !*w) return 0;
    char l[64], p[4096];
    snprintf(l, sizeof l, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(l, p, sizeof p - 1);
    if (n <= 0) return 0;
    p[n] = 0;
    return strstr(p, w) != NULL;
}
static int sync_(int fd, const char* name) {
    if (is(fd, "SHIM_SLOW")) sleep(1);
    if (is(fd, "SHIM_BAD")) return errno = EIO, -1;
    if (name[1] == 'd' && is(fd, "SHIM_BAD_ONCE")) {
        int m = open(getenv("SHIM_MARK"), O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (m >= 0) return close(m), errno = EIO, -1;
    }
    return ((int (*)(int))dlsym(RTLD_NEXT, name))(fd);
}
int fsync(int fd) { return sync_(fd, "fsync"); }
int fdatasync(int fd) { return sync_(fd, "fdatasync"); }
#define FULL(fd) if (is(fd, "SHIM_FULL")) return errno = ENOSPC, -1
ssize_t write(int fd, const void* b, size_t n) {
    FULL(fd);
    return ((ssize_t(*)(int, const void*, size_t))dlsym(RTLD_NEXT, "write"))(fd, b, n);
}
ssize_t pwrite(int fd, const void* b, size_t n, off_t a) {
    FULL(fd);
    return ((ssize_t(*)(int, const void*, size_t, off_t))dlsym(RTLD_NEXT, "pwrite"))(fd, b, n, a);
}
ssize_t pwrite64(int fd, const void* b, size_t n, off_t a) {
    FULL(fd);
    return ((ssize_t(*)(int, const void*, size_t, off_t))dlsym(RTLD_NEXT, "pwrite64"))(fd, b, n, a);
}
// SHIM_LIMIT=NAME:BYTES  in programs whose command line has NAME, a write past BYTES of a file fails (EFBIG), as on a
//                        full disk. Unlike the others this also meets what the C library writes by itself (fwrite)
#include <signal.h>
#include <sys/resource.h>
__attribute__((constructor)) static void limit(void) {
    const char* w = getenv("SHIM_LIMIT");
    if (!w) return;
    char name[256], line[8192];
    unsigned long long n;
    if (sscanf(w, "%255[^:]:%llu", name, &n) != 2) return;
    FILE* f = fopen("/proc/self/cmdline", "r");
    size_t k = f ? fread(line, 1, sizeof line - 1, f) : 0;
    if (f) fclose(f);
    for (size_t i = 0; i < k; i++) if (!line[i]) line[i] = ' ';
    line[k] = 0;
    line[strcspn(line, "\n")] = 0;
    char* a1 = strchr(line, ' ');  // the program itself, or the script that a python runs
    char* a2 = a1 ? strchr(a1 + 1, ' ') : NULL;
    if (a2 && strstr(line, "python")) *a2 = 0; else if (a1) *a1 = 0;
    if (!strstr(line, name)) return;
    signal(SIGXFSZ, SIG_IGN);
    struct rlimit r = {n, n};
    setrlimit(RLIMIT_FSIZE, &r);
}
