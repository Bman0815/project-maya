// include/maya/core/glm_phase_time.hpp - A122 (02.12.): load-phase timestamps.
//
// A start costs 33-54 s and the log does not say where they go.  This header adds MARKS ONLY:
// one stderr line per phase, no behaviour change, no ordering change, nothing on a hot path.
//
//   [phase] <what>  t=<s since THIS process started> (+<s since this thread's last mark>) dev=<n>
//
// t is measured from the process's own start (CLOCK_MONOTONIC minus the start time in
// /proc/self/stat), so the first mark already carries the dynamic-loader and init time.
// The delta is per thread: a layer split loads its three parts in three threads.
// MAYA_PHASE_MARKS=0 switches the lines off (the clock read is ~40 ns, the mark itself flushes).
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <unistd.h>   // sysconf(_SC_CLK_TCK)

namespace maya {
namespace core {

inline double phase_mono() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the monotonic instant at which THIS process was started, from /proc (same clock as phase_mono)
inline double phase_t0() {
    static const double t0 = [] {
        double up = 0.0, st = 0.0;
        if (FILE* f = std::fopen("/proc/uptime", "r")) {
            if (std::fscanf(f, "%lf", &up) != 1) up = 0.0;
            std::fclose(f);
        }
        if (FILE* f = std::fopen("/proc/self/stat", "r")) {
            char buf[8192];
            const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
            buf[n] = '\0';
            std::fclose(f);
            char* p = std::strrchr(buf, ')');
            if (p != nullptr) {   // after ')': field 3 (state) first; starttime is field 22 -> the 20th token
                int idx = 0;
                const char* q = p + 1;
                while (*q != '\0') {
                    while (*q == ' ') ++q;
                    if (*q == '\0') break;
                    char* end = nullptr;
                    const unsigned long long v = std::strtoull(q, &end, 10);
                    if (end == q) {   // the state field "S"/"R": not a number, skip the token
                        while (*q != ' ' && *q != '\0') ++q;
                        ++idx;
                        continue;
                    }
                    if (idx == 19) { st = (double) v; break; }
                    ++idx;
                    q = end;
                }
            }
        }
        const long hz = sysconf(_SC_CLK_TCK);
        const double boot_off = hz > 0 ? st / (double) hz : 0.0;
        return phase_mono() - (up - boot_off);
    }();
    return t0;
}

inline void phase_mark(const char* what, int dev = -1) {
    if (const char* off = std::getenv("MAYA_PHASE_MARKS"); off != nullptr && off[0] == '0') return;
    static thread_local double last = 0.0;
    const double now = phase_mono();
    const double d = last > 0.0 ? now - last : 0.0;
    last = now;
    if (dev >= 0)
        std::fprintf(stderr, "[phase] %-40s t=%8.3f s (+%7.3f) dev=%d\n", what, now - phase_t0(), d, dev);
    else
        std::fprintf(stderr, "[phase] %-40s t=%8.3f s (+%7.3f)\n", what, now - phase_t0(), d);
    std::fflush(stderr);
}

}   // namespace core
}   // namespace maya

#define MAYA_PHASE(...) ::maya::core::phase_mark(__VA_ARGS__)
