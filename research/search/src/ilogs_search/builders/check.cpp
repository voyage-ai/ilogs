// ilogs_check PATH.. [THREADS]        reads all files from the disk again and says which are not as they were written
// ilogs_check used PATH.. [THREADS]   the same for the bytes that programs get now, from memory if they are there
// ilogs_check write PATH.. [THREADS]  writes sums.bin (core/sums.hpp), the last file of a build: from then on the
//                                     segment is finished. All its files are on the disk before
// at MB_PER_S, before the paths: reads at most so fast, for a check beside searches
// PATH: a segment, a folder of segments (also of added ones, with their tables), or a single file, whose checksums are
// beside it as FILE.sums. Exit code 1: something is damaged, missing or without checksums; 2: nothing is, but there
// are files that are not of the segment.
#include <dirent.h>
#include <set>
#include "core/files.hpp"
#include "index/header.hpp"
using namespace ilogs_search;

static const u64 STEP = 1 << 20;  // bytes per read
static double g_rate = 0;         // bytes per second; 0: as fast as it goes
static void wait_for(double s) {
    timespec t{(time_t)s, (long)((s - (double)(time_t)s) * 1e9)};
    while (nanosleep(&t, &t) && errno == EINTR) {
    }
}
static bool is_folder(const std::string& p) {
    struct stat st;
    return !stat(p.c_str(), &st) && S_ISDIR(st.st_mode);
}
static bool ends(const std::string& s, const char* with) {
    const size_t n = strlen(with);
    return s.size() >= n && !s.compare(s.size() - n, n, with);
}
static std::vector<std::string> entries(const std::string& dir) {
    std::vector<std::string> v;
    DIR* d = opendir(dir.c_str());
    if (!d)
        throw std::runtime_error("cannot read the folder " + dir);
    while (const dirent* e = readdir(d))
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, ".."))
            v.push_back(e->d_name);
    closedir(d);
    std::sort(v.begin(), v.end());
    return v;
}
static void sync_path(const std::string& p, bool folder = false) {
    const int fd = open(p.c_str(), folder ? O_RDONLY | O_DIRECTORY : O_RDONLY);
    const bool ok = fd >= 0 && !fsync(fd);
    if (fd >= 0)
        close(fd);
    if (!ok)
        throw std::runtime_error("cannot write to the disk: " + p + ": " + strerror(errno));
}

// The files of a folder, or one file, read in steps by all threads
struct Files {
    struct One {
        std::string path;
        u64 size, first;
        int fd;
        std::atomic<u64> left;
    };
    std::vector<std::unique_ptr<One>> v;
    std::vector<std::pair<u32, u64>> steps;
    u64 pages = 0, bytes = 0;
    void add(const std::string& path, u64 size, int flags) {
        int fd = open(path.c_str(), O_RDONLY | flags);
        if (fd < 0 && flags)  // not every file system can read past the memory of the system
            fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("cannot open " + path + ": " + strerror(errno));
        for (u64 a = 0; a < size; a += STEP)
            steps.push_back({(u32)v.size(), a});
        v.emplace_back(new One{path, size, pages, fd, {(size + STEP - 1) / STEP}});
        pages += Sums::pages(size);
        bytes += size;
    }
    ~Files() {
        for (auto& x : v)
            close(x->fd);
    }
    // f(file, its page a, bytes, how many) for every step; how many = 0: it cannot be read. done(file) after its last
    template <class F, class D> void read(int threads, F f, D done) {
#pragma omp parallel num_threads((int)std::min<size_t>(threads, steps.size() + 1))
        {
            u8* const b = (u8*)aligned_alloc(SUM_PAGE, STEP);
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < steps.size(); i++) {
                One& x = *v[steps[i].first];
                const u64 a = steps[i].second, n = std::min(STEP, x.size - a);
                if (g_rate > 0) {
                    static const double begin = now();
                    static std::atomic<u64> before{0};
                    const double wait = begin + before.fetch_add(n) / g_rate - now();
                    if (wait > 0)
                        wait_for(wait);
                }
                u64 got = 0;
                while (got < n) {
                    const ssize_t r = pread(x.fd, b + got, STEP - got, a + got);
                    if (r < 0 && errno == EINTR)
                        continue;
                    if (r <= 0 || (got + r < n && r % SUM_PAGE))
                        break;
                    got += r;
                }
                f(x, a / SUM_PAGE, b, got < n ? 0 : n);
                if (!--x.left)
                    done(x);
            }
            free(b);
        }
    }
};

static void write_sums(const std::string& path, int threads, bool stage) {
    const bool folder = is_folder(path);
    const std::string to = folder ? path + "/sums.bin" : path + ".sums";
    if (const std::string f = path + "/hdr.bin"; folder && !access(f.c_str(), F_OK)) {
        Header h;  // the number of the format is given to nothing that was built without it
        pread_all(f, (u8*)&h, std::min<u64>(sizeof h, file_size(f)), 1);
        same_format(path, h.format);
    }
    if (stage &&
        (!folder || access((path + "/unfinished").c_str(), F_OK) || !access(to.c_str(), F_OK) || errno != ENOENT))
        throw std::runtime_error("checksums can only be staged for a new unfinished segment");
    if (!stage)
        unlink(to.c_str());
    Files in;
    std::string names;
    std::vector<SumsFile> f;
    for (auto& e : folder ? entries(path) : std::vector<std::string>{Sums::name_in(path)}) {
        const std::string p = folder ? path + "/" + e : path;
        if (is_folder(p) || (folder && (ends(e, ".tmp") || e == "unfinished")))
            continue;
        f.push_back({file_size(p), in.pages, (u32)names.size(), 0});
        in.add(p, f.back().size, 0);
        names += e + '\0';
    }
    std::vector<u32> sum(in.pages);
    std::atomic<bool> bad{false};
    in.read(
        threads,
        [&](const Files::One& x, u64 a, const u8* b, u64 n) {
            if (!n)  // only ever set: `bad = bad || ..` of one thread can take back what another one found
                bad = true;
            for (u64 i = 0; i < n; i += SUM_PAGE)
                sum[x.first + a + i / SUM_PAGE] = page_sum(b + i, std::min(SUM_PAGE, n - i));
        },
        [&](const Files::One& x) {
            if (fsync(x.fd))
                bad = true;
        });
    if (bad)
        throw std::runtime_error("cannot read or write the files of " + path);
    for (auto& x : in.v)
        if (!x->size)
            sync_path(x->path);
    if (folder)
        sync_path(path, true);
    SumsHeader h;
    h.files = f.size();
    for (auto& x : f)
        x.all = Sums::of_many(sum.data() + x.first, Sums::pages(x.size) * 4);
    const u64 head = sizeof h + f.size() * sizeof f[0] + names.size();
    h.sums = Sums::pages(head) * SUM_PAGE;
    h.bytes = h.sums + sum.size() * 4;
    std::vector<u8> o(h.sums);
    memcpy(&o[sizeof h], f.data(), f.size() * sizeof f[0]);
    memcpy(&o[sizeof h + f.size() * sizeof f[0]], names.data(), names.size());
    h.build = (u64)Sums::of_many(o.data(), o.size()) << 32 | Sums::of_many(sum.data(), sum.size() * 4);
    memcpy(o.data(), &h, sizeof h);
    h.own = Sums::of_many(o.data(), o.size());
    memcpy(o.data(), &h, sizeof h);
    o.insert(o.end(), (const u8*)sum.data(), (const u8*)(sum.data() + sum.size()));
    pwrite_all(to + ".tmp", o.data(), o.size(), 1);
    sync_path(to + ".tmp");
    // The parent publishes staged checksums only after every builder has exited.
    if (stage)
        return;
    if (rename((to + ".tmp").c_str(), to.c_str()))
        throw std::runtime_error("cannot write " + to);
    const std::string parent = folder ? path : Sums::folder(path);
    sync_path(parent.empty() ? "." : parent, true);
    if (folder) {
        sync_path(path + "/..", true);  // that the folder is there
        unlink((path + "/unfinished").c_str());
    }
}

struct Report {
    u64 bytes = 0, whole = 0;
    std::set<std::string> bad;  // lines
    size_t others = 0;          // of them about files that are not of the segment
};
static void check(const std::string& path, int threads, Report& r, bool used) {
    const bool folder = is_folder(path);
    const std::shared_ptr<Sums> s = folder ? Sums::at(path + "/sums.bin") : Sums::for_file(path);
    static std::shared_ptr<Sums> last;  // of many files in one folder: read once
    last = s;
    if (!s) {
        r.bad.insert(path + ": no checksums: it was not finished, or built by an older version");
        return;
    }
    const size_t before = r.bad.size();
    bool named = folder;
    Files in;
    std::vector<u64> of;  // file in s
    const std::string file = Sums::name_in(path);
    for (u64 i = 0; i < s->h->files; i++) {
        if (!folder && file != s->name(i))
            continue;
        const std::string p = folder ? path + "/" + s->name(i) : path;
        const SumsFile& x = s->f[i];
        named = true;
        struct stat st;
        if (stat(p.c_str(), &st)) {
            r.bad.insert(p + " is missing");
            continue;
        }
        if ((u64)st.st_size != x.size) {
            r.bad.insert(p + " has " + std::to_string(st.st_size) + " bytes, and " + std::to_string(x.size) +
                         " were written");
            continue;
        }
        in.add(p, x.size, used ? 0 : O_DIRECT);
        of.push_back(i);
    }
    if (!named)
        r.bad.insert(path + " is not of this build");
    if (folder)
        for (auto& e : entries(path))
            if (e != "sums.bin" && e != "unfinished" && !ends(e, ".tmp") && !is_folder(path + "/" + e) && !s->find(e))
                r.others += r.bad.insert(path + "/" + e + " is not of this build").second;
    std::vector<std::atomic<u64>> wrong(in.v.size()), first(in.v.size()), lost(in.v.size());
    for (auto& x : first)
        x = ~0ULL;
    std::map<const Files::One*, size_t> number;
    for (size_t i = 0; i < in.v.size(); i++)
        number[in.v[i].get()] = i;
    in.read(
        threads,
        [&](const Files::One& x, u64 a, const u8* b, u64 n) {
            const size_t k = number.at(&x);
            const auto at = [&](u64 page) {
                for (u64 y = first[k]; page < y && !first[k].compare_exchange_weak(y, page);) {
                }
            };
            if (!n) {
                lost[k]++;
                at(a);
            }
            for (u64 i = 0; i < n; i += SUM_PAGE)
                if (page_sum(b + i, std::min(SUM_PAGE, n - i)) != s->of(of[k])[a + i / SUM_PAGE]) {
                    wrong[k]++;
                    at(a + i / SUM_PAGE);
                }
        },
        [](const Files::One&) {});
    for (size_t k = 0; k < in.v.size(); k++) {
        const std::string from = ", the first at byte " + std::to_string(first[k] * SUM_PAGE);
        if (lost[k])
            r.bad.insert(in.v[k]->path + " cannot be read" + from);
        else if (wrong[k])
            r.bad.insert(in.v[k]->path + " is damaged: " + std::to_string(wrong[k]) + " of " +
                         std::to_string(Sums::pages(in.v[k]->size)) + " pages" + from);
    }
    r.bytes += in.bytes;
    r.whole += r.bad.size() == before;
}
// the segments and single files below a folder that is none itself
static void find(const std::string& path, std::vector<std::string>& to, bool top) {
    const auto there = [](const std::string& f) {
        return !access(f.c_str(), F_OK);
    };
    if (!is_folder(path) || there(path + "/sums.bin") || there(path + "/hdr.bin")) {
        to.push_back(path);
        return;
    }
    const size_t before = to.size();
    for (auto& e : entries(path))
        if (is_folder(path + "/" + e)) {
            if (top)
                find(path + "/" + e, to, false);
        } else if (ends(e, ".sums"))
            to.push_back(path + "/" + e.substr(0, e.size() - 5));
    if (top && to.size() == before)
        throw std::runtime_error("no segment in " + path);
}

int main(int argc, char** argv) {
    std::vector<std::string> v(argv + 1, argv + argc);
    const bool stage = !v.empty() && v[0] == "stage";
    const bool write = stage || (!v.empty() && v[0] == "write"), used = !v.empty() && v[0] == "used";
    if (write || used)
        v.erase(v.begin());
    if (v.size() > 1 && v[0] == "at") {
        g_rate = atof(v[1].c_str()) * 1e6;
        v.erase(v.begin(), v.begin() + 2);
    }
    int threads = 16;
    if (!v.empty() && !v.back().empty() && v.back().find_first_not_of("0123456789") == std::string::npos) {
        threads = std::max(1, atoi(v.back().c_str()));
        v.pop_back();
    }
    if (v.empty()) {
        fprintf(stderr, "usage: ilogs_check [used | write | stage] [at MB_PER_S] PATH.. [THREADS]\n");
        return 1;
    }
    try {
        const double t = now();
        if (write) {
            for (auto& p : v)
                write_sums(p, threads, stage);
            return 0;
        }
        std::vector<std::string> all;
        for (auto& p : v) {
            while (p.size() > 1 && p.back() == '/')
                p.pop_back();
            if (access(p.c_str(), F_OK))
                throw std::runtime_error("there is no " + p);
            find(p, all, true);
        }
        Report r;
        for (auto& p : all)
            try {
                check(p, threads, r, used);
            } catch (const std::exception& e) {
                r.bad.insert(e.what());
            }
        for (auto& x : r.bad)
            fprintf(used ? stderr : stdout, "%s\n", x.c_str());
        printf("%llu of %zu whole, %.2f GB read in %.1f s\n", (unsigned long long)r.whole, all.size(), r.bytes / 1e9,
               now() - t);
        return r.bad.size() > r.others ? 1 : r.others ? 2 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
