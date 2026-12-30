// Many servers of serve.hpp on this machine, to time the merging of up to a
// thousand of them. SIMULATED: the searches are waits, drawn from a
// distribution, with invented events; so are the network and the slow servers.
// The merging, the sockets (loopback) and the messages are real.
//   serve_sim MACHINES COPIES TOKEN_FILE PLAN.json     writes the plan for
//   scripts/bench_serve.py and serves until
//                                                      it is ended. One piece
//                                                      per machine, on COPIES
//                                                      machines
#include "serve.hpp"
#include <cmath>
#include <csignal>
#include <fstream>
#include <random>
#include <sched.h>
#include <sys/prctl.h>
using namespace ilogs_search;
using namespace ilogs_search::serve;

#pragma pack(push, 1)
struct Fake { // the query
  u64 seed;
  float density;           // matching events per piece, on average
  float median_us, p99_us; // of a search (lognormal)
  float net_us;            // there and back between two machines
  float slow, slow_ms;     // this share of the searches waits so much longer
  float bad, bad_ms; // this share of the machines makes every search wait so
                     // much longer
};
#pragma pack(pop)
static u64 mix(u64 x) {
  x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ x >> 27) * 0x94D049BB133111EBULL;
  return x ^ x >> 31;
}
struct Sim : Server {
  std::mt19937_64 r;
  std::normal_distribution<double> z;
  using Server::Server;
  static Fake fake(const std::string &s) {
    AskHead h;
    Fake f;
    memcpy(&h, s.data(), sizeof h);
    memcpy(&f, s.data() + h.size(), sizeof f);
    return f;
  }
  void arrived(int fd, std::string s) override {
    double us = 30;
    if (s[0] == ASK)
      us = fake(s).net_us;
    if (us <= 0)
      return start(fd, s);
    const u64 when = clock_ns() + (u64)(1000 * us * std::exp(.2 * z(r)));
    at(when, [this, fd, serial = conns[fd]->serial, s = std::move(s)] {
      if (conns[fd] && conns[fd]->serial == serial)
        start(fd, s);
    });
  }
  // a wait for all pieces of the request: a search of one more hardly adds to it
  void work(std::shared_ptr<Task> t) override {
    const std::string &s = t->frame;
    const Fake f = fake(s);
    AskHead h;
    memcpy(&h, s.data(), sizeof h);
    std::vector<u32> pieces(h.listed);
    memcpy(pieces.data(), s.data() + sizeof h, 4 * pieces.size());
    for (u32 i = h.lo; !h.listed && i < h.hi; i++)
      pieces.push_back(i);
    std::uniform_real_distribution<double> u;
    double us =
        f.median_us * std::exp(z(r) * std::log(f.p99_us / f.median_us) / 2.326);
    us += 1000 * (u(r) < f.slow ? f.slow_ms : 0) +
          1000 * (mix(me + 7) * 0x1p-64 < f.bad ? f.bad_ms : 0);
    Answer a;
    a.h.asked = pieces.size();
    for (size_t p = pieces.size(); p-- > 0;) {
      const u64 x = mix(f.seed * 1000003 + pieces[p]);
      const u64 n = (u64)f.density +
                    ((x >> 11) * 0x1p-53 < f.density - std::floor(f.density));
      a.h.events += n;
      for (u64 i = 0; i < n && a.top.size() < h.k; i++)
        a.top.push_back({0, pieces[p], n - 1 - i});
    }
    at(clock_ns() + (u64)(1000 * us),
       [this, key = t->key, b = a.write()] { take(key, b.data(), b.size()); });
  }
};

int main(int argc, char **argv) {
  const u32 M = atoi(argv[1]), R = atoi(argv[2]);
  std::ifstream tf(argv[3], std::ios::binary);
  const std::string token((std::istreambuf_iterator<char>(tf)), {});
  if (argc != 5 || token.size() < 16 || !M || !R)
    return fprintf(stderr, "serve_sim MACHINES COPIES TOKEN_FILE PLAN.json\n"),
           1;
  std::vector<int> listening;
  std::vector<sockaddr_in> where;
  std::vector<std::vector<u32>> owners(M);
  for (u32 m = 0; m < M; m++) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t n = sizeof a;
    if (bind(fd, (sockaddr *)&a, sizeof a) || listen(fd, 4096) ||
        getsockname(fd, (sockaddr *)&a, &n))
      return perror("socket"), 1;
    listening.push_back(fd);
    where.push_back(a);
    for (u32 c = 0; c < std::min(R, M); c++)
      owners[m].push_back((m + c * (M / R) + c) % M);
  }
  cpu_set_t all;
  sched_getaffinity(0, sizeof all, &all);
  std::vector<int> cpus;
  for (int c = 0; c < CPU_SETSIZE; c++)
    if (CPU_ISSET(c, &all))
      cpus.push_back(c);
  const int spare = std::min<int>(16, cpus.size() / 4); // for the clients
  std::vector<pid_t> pids;
  for (u32 m = 0; m < M; m++) {
    const pid_t p = fork();
    if (!p) {
      prctl(PR_SET_PDEATHSIG, SIGKILL);
      prctl(PR_SET_TIMERSLACK, 1);
      for (u32 i = 0; i < M; i++)
        if (i != m)
          close(listening[i]);
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(cpus[spare + m % (cpus.size() - spare)], &one);
      sched_setaffinity(0, sizeof one, &one);
      const Plan plan(owners, M);
      Board board(1);
      Workers workers(M, 1, board);
      workers.all_ready();
      std::vector<Server *> threads;
      Sim s(m, where, plan, token, workers, threads, listening[m], -1);
      s.r.seed(mix(m + 1));
      s.run();
    }
    pids.push_back(p);
  }
  for (int fd : listening)
    close(fd); // or the kernel would still accept connections for a server that
               // was killed
  std::ofstream o(std::string(argv[4]) + ".tmp");
  o << "{\"token\": \"" << argv[3] << "\", \"cpus\": [";
  for (int i = 0; i < spare; i++)
    o << (i ? ", " : "") << cpus[i];
  o << "], \"pids\": [";
  for (u32 m = 0; m < M; m++)
    o << (m ? ", " : "") << pids[m];
  o << "], \"machines\": [";
  for (u32 m = 0; m < M; m++)
    o << (m ? ", " : "") << "[\"127.0.0.1\", " << ntohs(where[m].sin_port)
      << "]";
  o << "]}";
  o.close();
  rename((std::string(argv[4]) + ".tmp").c_str(), argv[4]);
  pause();
}
