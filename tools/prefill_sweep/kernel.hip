// Prefill sweep driver — chunk-size axis, engine-line parser, c0/c1 fit. Host side, no device code.
//
// What it does
//   One fixed prompt (21,752 tokens target), swept over the engine's chunk size
//   (PREFILL = T_max), R measured runs per configuration, caches dropped between runs.
//   Every number is taken from the ENGINE'S OWN summary line, never from a host clock:
//
//       glm prefill: 21752 tokens in 67700.4 ms (3.11 ms/token, 321 tok/s), 6 chunks of 3648
//                    tokens | CUDA0 22500 ms (hop in 300 ms), CUDA1 21000 ms, CUDA2 20000 ms
//
//   Format sources (verbatim from this tree, src/core/glm_prefill.cu):
//     :5847  the summary line (split path, with the per-part suffix)
//     :5870  the verbose variant (suffix " | staged experts: ...")  -> accepted, suffix ignored
//     :5892  the decode-gap variant ("... in X ms with N decode gaps (...)") -> tokens+ms only
//
//   Then it aggregates per configuration (median, min/max, spread, MAD) and fits the two
//   parameters of the prefill model
//
//       wall_ms = (k + n_stages - 1) * (c0 + c1 * tokens_per_chunk)
//
//   with c0 the per-chunk fixed cost (plan, expert staging, ring setup) and c1 the per-token
//   cost, n_stages = 3. The optimum chunk length follows as k* = sqrt(2*c1*n/c0),
//   T_opt = n/k*. The fit is why the sweep exists: it replaces a per-chunk cost inherited from
//   another engine's sweep with a number measured on this one.
//
//   The fit reads (chunks, chunk_tokens) from the engine's own line, so it stays valid when
//   MAYA_GLM_PREFILL_MIN_CHUNKS changes the plan: k is never assumed, only parsed.
//
// Attribution mechanism (adopted, not pasted)
//   denisnotes357-prog_GLM-5.3-Uncensored-Maya@ca102bd24f097146f522222189020735d0af1b97
//   tools/hip/bench_prefill.py (MIT License, (c) 2026 Niko1221 and the Strata contributors,
//   (c) 2026 denisnotes357-prog): log offset before the request, exactly one line after it,
//   and a fresh prompt must not reuse cached tokens. Rebuilt here as: the bench command must
//   print the log delta of ONE request, the parser takes the LAST "glm prefill:" line of that
//   delta, and a `prompt_ms=<timings.prompt_ms>` line, when present, is compared against the
//   prefill line - a mismatch means the line belongs to another request or the prompt came
//   from the cache. That check is why a run is marked invalid instead of silently recorded.
//
//   bench-one.sh next to this file is the concrete bench command for a local server.
//
// Build (box, no GPU needed):
//   hipcc -O3 --offload-arch=gfx906 -ffp-contract=off --save-temps kernel.hip -o kernel
//   ./kernel --selftest     ->  "SELFTEST ok"
//
// Spelling of "geschätzt": every number this program produces is either parsed from the engine
// line or a float computation over parsed values. It estimates nothing.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/wait.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pfsw {

// ---------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------

static bool starts_with(const std::string& s, const char* p) {
    size_t n = std::strlen(p);
    return s.size() >= n && std::memcmp(s.data(), p, n) == 0;
}

static std::string replace_all(std::string s, const std::string& key, const std::string& val) {
    size_t pos = 0;
    while ((pos = s.find(key, pos)) != std::string::npos) {
        s.replace(pos, key.size(), val);
        pos += val.size();
    }
    return s;
}

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", (unsigned)c);
                    o += b;
                } else {
                    o += (char)c;
                }
        }
    }
    return o;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double mad_pct(const std::vector<double>& v, double med) {
    if (v.empty() || med == 0.0) return 0.0;
    std::vector<double> d;
    d.reserve(v.size());
    for (double x : v) d.push_back(std::fabs(x - med));
    return 100.0 * median(d) / med;
}

// ---------------------------------------------------------------------------------------------
// engine summary line
// ---------------------------------------------------------------------------------------------

struct Part {
    int dev = 0;
    double ms = 0.0;
    double hop_ms = 0.0;   // -1 = not printed
};

struct Engine {
    long long tokens = 0;
    double ms = 0.0;
    bool has_rates = false;
    double ms_per_token = 0.0;
    double tps = 0.0;
    bool has_chunk = false;
    int chunks = 0;
    int chunk_tokens = 0;
    bool decode_gaps = false;
    std::vector<Part> parts;
};

// a tiny cursor over a C string, so the parser reads exactly what the engine printed
struct Cur {
    const char* p;
    const char* end;
    bool lit(const char* s) {
        size_t n = std::strlen(s);
        if ((size_t)(end - p) < n || std::memcmp(p, s, n) != 0) return false;
        p += n;
        return true;
    }
    bool num_ll(long long& v) {
        char* e = nullptr;
        v = std::strtoll(p, &e, 10);
        if (e == p || e > end) return false;
        p = e;
        return true;
    }
    bool num_d(double& v) {
        char* e = nullptr;
        v = std::strtod(p, &e);
        if (e == p || e > end) return false;
        p = e;
        return true;
    }
    std::string rest() const { return std::string(p, end); }
};

static void parse_parts(const std::string& tail, Engine& e) {
    // "CUDA0 22500 ms (hop in 300 ms), CUDA1 21000 ms" — only dev/ms/hop, nothing else
    const char* s = tail.c_str();
    const char* q = s;
    while ((q = std::strstr(q, "CUDA")) != nullptr) {
        int dev = -1;
        double ms = 0.0;
        if (std::sscanf(q, "CUDA%d %lf ms", &dev, &ms) == 2 && dev >= 0 && ms > 0.0) {
            Part pt;
            pt.dev = dev;
            pt.ms = ms;
            pt.hop_ms = -1.0;
            const char* h = std::strstr(q, "hop in ");
            double hop = 0.0;
            if (h && std::sscanf(h, "hop in %lf ms", &hop) == 1 && hop >= 0.0) pt.hop_ms = hop;
            e.parts.push_back(pt);
        }
        q += 4;
    }
}

// true if the line is an engine prefill summary; `why` carries the reason when it is not
static bool parse_engine_line(const std::string& line, Engine& e, std::string& why) {
    e = Engine();
    const char* found = std::strstr(line.c_str(), "glm prefill: ");
    if (!found) {
        why = "no 'glm prefill:' in the line";
        return false;
    }
    Cur c{found + std::strlen("glm prefill: "), line.c_str() + line.size()};
    long long tok = 0;
    double ms = 0.0;
    if (!c.num_ll(tok) || !c.lit(" tokens in ") || !c.num_d(ms)) {
        why = "tokens/ms not parseable";
        return false;
    }
    if (tok <= 0) { why = "tokens <= 0"; return false; }
    if (ms <= 0.0) { why = "ms <= 0"; return false; }
    if (!c.lit(" ms")) { why = "no ' ms' after the number"; return false; }
    e.tokens = tok;
    e.ms = ms;

    if (c.lit(" with ")) {           // :5593 — the decode-gap variant carries no chunk info
        e.decode_gaps = true;
        e.has_chunk = false;
        return true;
    }
    if (c.lit(" (")) {
        double mt = 0.0, tps = 0.0;
        if (!c.num_d(mt) || !c.lit(" ms/token, ") || !c.num_d(tps) || !c.lit(" tok/s)")) {
            why = "rates in the parentheses not parseable";
            return false;
        }
        e.has_rates = true;
        e.ms_per_token = mt;
        e.tps = tps;
    }
    if (c.lit(", ")) {
        long long k = 0, t = 0;
        if (!c.num_ll(k) || !c.lit(" chunk")) { why = "chunk count not parseable"; return false; }
        c.lit("s");
        if (!c.lit(" of ") || !c.num_ll(t) || !c.lit(" token")) { why = "' of N tokens' not parseable"; return false; }
        c.lit("s");
        if (k <= 0 || t <= 0) { why = "chunks/chunk_tokens <= 0"; return false; }
        e.has_chunk = true;
        e.chunks = (int)k;
        e.chunk_tokens = (int)t;
    }
    if (c.lit(" | ")) parse_parts(c.rest(), e);
    return true;
}

// ---------------------------------------------------------------------------------------------
// command execution
// ---------------------------------------------------------------------------------------------

struct Exec {
    virtual ~Exec() {}
    // runs `cmd`, returns stdout, sets rc (exit status of the shell, -1 on spawn failure)
    virtual std::string run(const std::string& cmd, int& rc) = 0;
};

struct ShellExec : Exec {
    std::string run(const std::string& cmd, int& rc) override {
        rc = -1;
        FILE* f = ::popen(cmd.c_str(), "r");
        if (!f) return std::string();
        std::string out;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
        int st = ::pclose(f);
        if (st >= 0) rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
// configuration and records
// ---------------------------------------------------------------------------------------------

struct Opts {
    std::vector<int> prefill{4096};
    int runs = 6;
    int discard = 4;
    long long tokens = 21752;
    double chars_per_token = 3.7;
    double attrib_tol = 0.5;          // 50 % — a cache hit is ~100 % off, a real run is ~1 %
    std::string label = "prefill";
    std::string out_dir = "sweep-out";
    std::string jsonl_path;           // default: <out_dir>/sweep.jsonl
    std::string table_path;           // default: <out_dir>/table.txt
    std::string start_cmd;
    std::string stop_cmd;
    std::string health_cmd;
    std::string bench_cmd;
    std::string drop_cmd = "sync; echo 3 >| /proc/sys/vm/drop_caches";
    int health_timeout_s = 240;
    bool write_files = true;
};

struct Rec {
    int prefill = 0;
    int run = 0;
    bool discard = false;
    Engine e;
    double prompt_ms = -1.0;
    bool valid = false;
    std::string note;
    std::string raw;
};

struct Summary {
    int prefill = 0;
    int n_total = 0;      // measured runs attempted
    int n_ok = 0;         // measured runs valid
    int n_bad = 0;
    int n_deducted = 0;   // runs rejected by the attribution check
    int chunks = 0;
    int chunk_tokens = 0;
    double med_ms = 0.0, med_tps = 0.0, min_tps = 0.0, max_tps = 0.0;
    double spread_pct = 0.0, mad = 0.0;
    double part_max_ms = 0.0, hop_sum_ms = 0.0;
    bool usable = false;
};

struct Fit {
    bool ok = false;
    std::string why;
    int n_points = 0;
    double c0_ms = 0.0;        // per-chunk fixed cost
    double c1_ms_per_tok = 0.0;
    double rms_pct = 0.0;
    double k_star = 0.0;
    double t_opt = 0.0;
    long long n_tokens = 0;
};

struct Sweep {
    Opts o;
    std::vector<Rec> recs;
    std::vector<Summary> sums;
    Fit fit;
    int winner = -1;          // index into sums, -1 = none
    bool winner_separated = false;
    int exit_code = 0;
};

// ---------------------------------------------------------------------------------------------
// prompt
// ---------------------------------------------------------------------------------------------

// the chain's EN pillar paragraph — same prose as A097/A175/A193, so the token mix is comparable
static const char* kPara =
    "A heat exchanger transfers thermal energy between two fluids that never mix. The plates are "
    "stacked with narrow gaps, and the flow direction alternates between adjacent channels. Because "
    "the temperature difference falls along the path, the mean driving force is lower than the inlet "
    "difference. Fouling adds a resistance that grows over time and is usually the reason a unit is "
    "cleaned. Pressure drop rises with the square of the flow rate, so the pump duty and the cleaning "
    "interval trade against each other, and a coalescer stage downstream of the separator removes the "
    "last droplets before the gas leaves the vessel. Drainage of the separated phase depends on the "
    "geometry of the collecting chamber, on the viscosity ratio and on the residence time, and a "
    "poorly drained chamber re-entrains what the plates had already captured. ";

static std::string make_prompt(const Opts& o, int run) {
    const size_t target = (size_t)((double)o.tokens * o.chars_per_token + 0.5);
    char head[256];
    std::snprintf(head, sizeof head,
                  "Session nonce %s-%lld-r%04d. Read the notes and answer the question at the end.\n",
                  o.label.c_str(), (long long)o.tokens, run);
    std::string s = head;
    char note[32];
    for (int i = 0; s.size() < target; ++i) {
        std::snprintf(note, sizeof note, "[note %05d] ", i);
        s += note;
        s += kPara;
        s += "\n";
    }
    s += "Question: name the state of the device that must be removed.\n";
    return s;
}

// ---------------------------------------------------------------------------------------------
// the sweep
// ---------------------------------------------------------------------------------------------

static std::string subst(const std::string& t, int prefill, int run, long long tokens,
                         const std::string& prompt_path) {
    std::string s = t;
    s = replace_all(s, "{PREFILL}", std::to_string(prefill));
    s = replace_all(s, "{RUN}", std::to_string(run));
    s = replace_all(s, "{TOKENS}", std::to_string(tokens));
    s = replace_all(s, "{PROMPT}", prompt_path);
    return s;
}

static void parse_bench_output(const std::string& out, Rec& r) {
    // convention: the bench command prints the engine-log delta of exactly ONE request,
    // verbatim, plus optionally "prompt_ms=<timings.prompt_ms>"
    r.raw = out;
    std::string last_chunk_line;
    bool have_line = false;
    double prompt_ms = -1.0;
    size_t pos = 0;
    while (pos <= out.size()) {
        size_t nl = out.find('\n', pos);
        std::string line = out.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = (nl == std::string::npos) ? out.size() + 1 : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (starts_with(line, "prompt_ms=")) {
            prompt_ms = std::atof(line.c_str() + 10);
            continue;
        }
        if (line.find("glm prefill: ") != std::string::npos) {
            last_chunk_line = line;    // the engine may print chunk details first; the summary is last
            have_line = true;
        }
    }
    r.prompt_ms = prompt_ms;
    if (!have_line) {
        r.valid = false;
        r.note = "no engine summary line in the bench output";
        return;
    }
    Engine e;
    std::string why;
    if (!parse_engine_line(last_chunk_line, e, why)) {
        r.valid = false;
        r.note = "parse failed: " + why;
        if (!last_chunk_line.empty()) r.note += " | line: " + last_chunk_line.substr(0, 160);
        return;
    }
    r.e = e;
    if (e.has_rates) {
        const double model_tps = 1000.0 * (double)e.tokens / e.ms;
        if (std::fabs(e.tps - model_tps) > 1.0) {
            r.note = "engine's tps field disagrees with tokens/ms by more than 1 tok/s";
        }
    }
    if (prompt_ms > 0.0) {
        const double rel = std::fabs(prompt_ms - e.ms) / e.ms;
        if (rel > 0.05) {   // recorded in the note, the tolerance decides below
            r.note = "prompt_ms " + std::to_string((long long)prompt_ms) +
                     " vs engine prefill " + std::to_string((long long)e.ms) + " ms";
        }
        if (rel > 0.50) {
            r.valid = false;
            r.note = "attribution/cache hit: prompt_ms vs engine line differ by " +
                     std::to_string((long long)(100.0 * rel)) + " %";
            return;
        }
    }
    if (e.has_chunk && e.chunks > 0 && e.chunk_tokens > 0) {
        const long long filled = (long long)e.chunks * e.chunk_tokens;
        if (filled < e.tokens) {
            r.valid = false;
            r.note = "chunks x chunk_tokens smaller than tokens";
            return;
        }
    }
    r.valid = true;
}

static void aggregate(Sweep& sw) {
    sw.sums.clear();
    for (int pf : sw.o.prefill) {
        Summary s;
        s.prefill = pf;
        std::vector<double> msv, tpsv;
        int chunks = 0, ctok = 0;
        double pmax = 0.0, hops = 0.0;
        for (const Rec& r : sw.recs) {
            if (r.prefill != pf || r.discard) continue;
            s.n_total++;
            if (!r.valid) {
                s.n_bad++;
                if (starts_with(r.note, "attribution")) s.n_deducted++;
                continue;
            }
            s.n_ok++;
            msv.push_back(r.e.ms);
            tpsv.push_back(1000.0 * (double)r.e.tokens / r.e.ms);
            if (r.e.has_chunk) {
                chunks = r.e.chunks;
                ctok = r.e.chunk_tokens;
            }
            for (const Part& p : r.e.parts) {
                pmax = std::max(pmax, p.ms);
                if (p.hop_ms > 0.0) hops = std::max(hops, p.hop_ms);
            }
        }
        s.chunks = chunks;
        s.chunk_tokens = ctok;
        s.part_max_ms = pmax;
        s.hop_sum_ms = hops;
        if (s.n_ok > 0) {
            s.med_ms = median(msv);
            s.med_tps = median(tpsv);
            s.min_tps = *std::min_element(tpsv.begin(), tpsv.end());
            s.max_tps = *std::max_element(tpsv.begin(), tpsv.end());
            s.spread_pct = s.med_tps > 0.0 ? 100.0 * (s.max_tps - s.min_tps) / s.med_tps : 0.0;
            s.mad = mad_pct(tpsv, s.med_tps);
            s.usable = true;
        }
        sw.sums.push_back(s);
    }
}

// least squares over  wall_ms = (k+2)*c0 + (k+2)*L*c1  (n_stages = 3)
static Fit fit_model(const Sweep& sw) {
    Fit f;
    double S11 = 0, S12 = 0, S22 = 0, T1 = 0, T2 = 0;
    long long tok_sum = 0;
    std::vector<double> xs1, xs2;
    std::vector<std::pair<double, double>> yx;   // y, x1 (for residuals)
    for (const Rec& r : sw.recs) {
        if (r.discard || !r.valid) continue;
        if (!r.e.has_chunk || r.e.chunks < 1 || r.e.chunk_tokens < 1) continue;
        const double x1 = (double)(r.e.chunks + 2);
        const double x2 = x1 * (double)r.e.chunk_tokens;
        S11 += x1 * x1; S12 += x1 * x2; S22 += x2 * x2;
        T1 += x1 * r.e.ms; T2 += x2 * r.e.ms;
        xs1.push_back(x1); xs2.push_back(x2);
        yx.push_back({r.e.ms, x1});
        tok_sum += r.e.tokens;
        f.n_points++;
    }
    if (f.n_points < 2) {
        f.why = "fewer than 2 usable runs with chunk information";
        return f;
    }
    const double det = S11 * S22 - S12 * S12;
    const double scale = (S11 * S22 > 0.0) ? S11 * S22 : 1.0;
    if (std::fabs(det) < 1e-9 * scale) {
        f.why = "degenerate: all runs have the same (chunks, chunk_tokens)";
        return f;
    }
    const double c0 = (T1 * S22 - T2 * S12) / det;
    const double c1 = (S11 * T2 - S12 * T1) / det;
    if (!(c0 > 0.0) || !(c1 > 0.0)) {
        f.why = "fit returned a non-positive parameter (override by noise, not a physical result)";
        return f;
    }
    double ss = 0.0;
    for (const Rec& r : sw.recs) {
        if (r.discard || !r.valid || !r.e.has_chunk) continue;
        const double pred = (double)(r.e.chunks + 2) * (c0 + c1 * (double)r.e.chunk_tokens);
        const double rel = (pred - r.e.ms) / r.e.ms;
        ss += rel * rel;
    }
    f.c0_ms = c0;
    f.c1_ms_per_tok = c1;
    f.rms_pct = 100.0 * std::sqrt(ss / (double)f.n_points);
    f.n_tokens = f.n_points ? tok_sum / f.n_points : 0;
    if (f.n_tokens > 0) {
        f.k_star = std::sqrt(2.0 * c1 * (double)f.n_tokens / c0);
        f.t_opt = (double)f.n_tokens / f.k_star;
    }
    f.ok = true;
    return f;
}

static void pick_winner(Sweep& sw) {
    sw.winner = -1;
    sw.winner_separated = false;
    int best = -1, second = -1;
    for (size_t i = 0; i < sw.sums.size(); ++i) {
        if (!sw.sums[i].usable) continue;
        if (best < 0 || sw.sums[i].med_tps > sw.sums[best].med_tps) {
            second = best;
            best = (int)i;
        } else if (second < 0 || sw.sums[i].med_tps > sw.sums[second].med_tps) {
            second = (int)i;
        }
    }
    sw.winner = best;
    if (best < 0) return;
    sw.winner_separated = true;
    if (second >= 0) {
        const Summary& a = sw.sums[best];
        const Summary& b = sw.sums[second];
        const double gap_pct = 100.0 * (a.med_tps - b.med_tps) / b.med_tps;
        const double tol = std::max(a.spread_pct, b.spread_pct);
        if (gap_pct <= tol) sw.winner_separated = false;
    }
}

// ---------------------------------------------------------------------------------------------
// rendering (deterministic: no clocks, no paths, no environment)
// ---------------------------------------------------------------------------------------------

static std::string render_jsonl(const Sweep& sw) {
    std::string o;
    char b[256];
    for (const Rec& r : sw.recs) {
        std::snprintf(b, sizeof b, "{\"kind\":\"run\",\"prefill\":%d,\"run\":%d,\"discard\":%s",
                      r.prefill, r.run, r.discard ? "true" : "false");
        o += b;
        std::snprintf(b, sizeof b, ",\"tokens\":%lld,\"ms\":%.3f,\"tps\":%.3f",
                      r.e.tokens, r.e.ms, r.e.ms > 0.0 ? 1000.0 * (double)r.e.tokens / r.e.ms : 0.0);
        o += b;
        std::snprintf(b, sizeof b, ",\"chunks\":%d,\"chunk_tokens\":%d,\"prompt_ms\":%.3f",
                      r.e.chunks, r.e.chunk_tokens, r.prompt_ms);
        o += b;
        std::snprintf(b, sizeof b, ",\"valid\":%s,\"note\":\"%s\"", r.valid ? "true" : "false",
                      json_escape(r.note).c_str());
        o += b;
        o += ",\"parts\":[";
        for (size_t i = 0; i < r.e.parts.size(); ++i) {
            std::snprintf(b, sizeof b, "%s{\"dev\":%d,\"ms\":%.3f,\"hop_ms\":%.3f}",
                          i ? "," : "", r.e.parts[i].dev, r.e.parts[i].ms, r.e.parts[i].hop_ms);
            o += b;
        }
        o += "],\"line\":\"";
        o += json_escape(r.raw);
        o += "\"}\n";
    }
    for (const Summary& s : sw.sums) {
        std::snprintf(b, sizeof b,
                      "{\"kind\":\"summary\",\"prefill\":%d,\"n_total\":%d,\"n_ok\":%d,\"n_bad\":%d,"
                      "\"n_attribution\":%d,\"chunks\":%d,\"chunk_tokens\":%d,\"usable\":%s",
                      s.prefill, s.n_total, s.n_ok, s.n_bad, s.n_deducted, s.chunks, s.chunk_tokens,
                      s.usable ? "true" : "false");
        o += b;
        std::snprintf(b, sizeof b,
                      ",\"med_ms\":%.3f,\"med_tps\":%.3f,\"min_tps\":%.3f,\"max_tps\":%.3f,"
                      "\"spread_pct\":%.3f,\"mad_pct\":%.3f,\"part_max_ms\":%.3f,\"hop_ms\":%.3f}\n",
                      s.med_ms, s.med_tps, s.min_tps, s.max_tps, s.spread_pct, s.mad,
                      s.part_max_ms, s.hop_sum_ms);
        o += b;
    }
    if (sw.fit.ok) {
        std::snprintf(b, sizeof b,
                      "{\"kind\":\"fit\",\"ok\":true,\"n_points\":%d,\"c0_ms\":%.3f,"
                      "\"c1_ms_per_token\":%.6f,\"rms_pct\":%.4f,\"k_star\":%.3f,\"t_opt\":%.1f,"
                      "\"tokens\":%lld}\n",
                      sw.fit.n_points, sw.fit.c0_ms, sw.fit.c1_ms_per_tok, sw.fit.rms_pct,
                      sw.fit.k_star, sw.fit.t_opt, sw.fit.n_tokens);
    } else {
        std::snprintf(b, sizeof b, "{\"kind\":\"fit\",\"ok\":false,\"why\":\"%s\"}\n",
                      json_escape(sw.fit.why).c_str());
    }
    o += b;
    if (sw.winner >= 0) {
        const Summary& w = sw.sums[sw.winner];
        std::snprintf(b, sizeof b,
                      "{\"kind\":\"winner\",\"prefill\":%d,\"med_tps\":%.3f,\"spread_pct\":%.3f,"
                      "\"separated\":%s}\n",
                      w.prefill, w.med_tps, w.spread_pct, sw.winner_separated ? "true" : "false");
    } else {
        std::snprintf(b, sizeof b, "{\"kind\":\"winner\",\"prefill\":null,\"med_tps\":null}\n");
    }
    o += b;
    return o;
}

static std::string render_table(const Sweep& sw) {
    std::string o;
    char b[512];
    std::snprintf(b, sizeof b,
                  "prefill sweep — fixed prompt %lld tokens, PREFILL as the axis, %d discard + %d runs\n",
                  (long long)sw.o.tokens, sw.o.discard, sw.o.runs);
    o += b;
    std::snprintf(b, sizeof b,
                  "%-8s %5s %5s %5s %6s %10s %10s %8s %8s %8s %8s\n",
                  "PREFILL", "ok", "bad", "chunk", "of", "med_ms", "med_tps", "min", "max",
                  "spread%", "mad%");
    o += b;
    for (const Summary& s : sw.sums) {
        std::snprintf(b, sizeof b,
                      "%-8d %5d %5d %5d %6d %10.1f %10.1f %8.1f %8.1f %8.2f %8.2f\n",
                      s.prefill, s.n_ok, s.n_bad, s.chunks, s.chunk_tokens, s.med_ms, s.med_tps,
                      s.min_tps, s.max_tps, s.spread_pct, s.mad);
        o += b;
    }
    if (sw.fit.ok) {
        std::snprintf(b, sizeof b,
                      "fit  c0 = %.1f ms per chunk, c1 = %.3f ms/token, rms %.2f %%, "
                      "n = %lld tokens -> k* = %.2f, T_opt = %.0f tokens\n",
                      sw.fit.c0_ms, sw.fit.c1_ms_per_tok, sw.fit.rms_pct, sw.fit.n_tokens,
                      sw.fit.k_star, sw.fit.t_opt);
        o += b;
    } else {
        std::snprintf(b, sizeof b, "fit  NOT possible: %s\n", sw.fit.why.c_str());
        o += b;
    }
    if (sw.winner >= 0) {
        const Summary& w = sw.sums[sw.winner];
        std::snprintf(b, sizeof b, "winner PREFILL=%d  median %.1f tok/s  spread %.2f %%  (%s)\n",
                      w.prefill, w.med_tps, w.spread_pct,
                      sw.winner_separated ? "separated from the runner-up" : "NOT separated: inside the spread");
        o += b;
    } else {
        std::snprintf(b, sizeof b, "winner none: no configuration produced a valid measured run\n");
        o += b;
    }
    return o;
}

// ---------------------------------------------------------------------------------------------
// driving the sweep
// ---------------------------------------------------------------------------------------------

static bool wait_health(Exec& ex, const Opts& o, int timeout_s, std::string& why) {
    if (o.health_cmd.empty()) return true;
    int waited = 0;
    while (waited <= timeout_s) {
        int rc = -1;
        ex.run(subst(o.health_cmd, 0, 0, o.tokens, std::string()), rc);
        if (rc == 0) return true;
        if (waited >= timeout_s) break;
        ::sleep(2);
        waited += 2;
    }
    why = "health did not answer within " + std::to_string(timeout_s) + " s";
    return false;
}

static int run_sweep(const Opts& in, Exec& ex, Sweep& sw, std::string& err) {
    sw = Sweep();
    sw.o = in;
    const std::string prompt = make_prompt(in, 0);
    std::string prompt_path;
    if (in.write_files) {
        prompt_path = in.out_dir + "/prompt.txt";
        FILE* f = std::fopen(prompt_path.c_str(), "wb");
        if (!f) { err = "cannot write " + prompt_path; return 4; }
        std::fwrite(prompt.data(), 1, prompt.size(), f);
        std::fclose(f);
    }
    for (int pf : in.prefill) {
        if (!in.stop_cmd.empty()) { int rc = -1; ex.run(in.stop_cmd, rc); }
        if (!in.start_cmd.empty()) {
            int rc = -1;
            std::string log = ex.run(subst(in.start_cmd, pf, 0, in.tokens, prompt_path), rc);
            if (rc != 0) {
                Rec r;
                r.prefill = pf; r.run = -1; r.discard = false; r.valid = false;
                r.note = "start command failed rc=" + std::to_string(rc);
                r.raw = log;
                sw.recs.push_back(r);
                continue;
            }
        }
        std::string why;
        if (!wait_health(ex, in, in.health_timeout_s, why)) {
            Rec r;
            r.prefill = pf; r.run = -1; r.discard = false; r.valid = false;
            r.note = why;
            sw.recs.push_back(r);
            continue;
        }
        for (int i = 0; i < in.discard + in.runs; ++i) {
            Rec r;
            r.prefill = pf;
            r.run = i;
            r.discard = (i < in.discard);
            if (!in.drop_cmd.empty()) { int rc = -1; ex.run(in.drop_cmd, rc); }
            int rc = -1;
            const std::string out = ex.run(subst(in.bench_cmd, pf, i, in.tokens, prompt_path), rc);
            if (rc != 0) {
                r.valid = false;
                r.note = "bench command failed rc=" + std::to_string(rc);
                r.raw = out;
            } else {
                parse_bench_output(out, r);
            }
            sw.recs.push_back(r);
        }
        if (!in.stop_cmd.empty()) { int rc = -1; ex.run(in.stop_cmd, rc); }
    }
    aggregate(sw);
    sw.fit = fit_model(sw);
    pick_winner(sw);
    int usable = 0;
    int bad = 0;
    for (const Summary& s : sw.sums) {
        if (s.usable) usable++;
        bad += s.n_bad;
    }
    sw.exit_code = (usable == 0) ? 4 : (bad ? 3 : 0);
    return sw.exit_code;
}

static bool write_text(const std::string& path, const std::string& data, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    const size_t n = std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    if (n != data.size()) { err = "short write " + path; return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------
// self test
// ---------------------------------------------------------------------------------------------

struct FakeExec : Exec {
    int corrupt_prefill = -1, corrupt_run = -1;     // prints a garbage line for that run
    int stale_prefill = -1, stale_run = -1;         // prints another request's numbers
    int fail_prefill = -1, fail_run = -1;           // rc=1
    long long n = 21752;
    double c0 = 800.0, c1 = 2.1;
    static int grab(const std::string& cmd, const char* key) {
        const char* p = std::strstr(cmd.c_str(), key);
        if (!p) return -1;
        return std::atoi(p + std::strlen(key));
    }
    std::string run(const std::string& cmd, int& rc) override {
        rc = 0;
        if (cmd.find("fake:health") != std::string::npos) return std::string();
        if (cmd.find("fake:bench") == std::string::npos) return std::string();
        const int pf = grab(cmd, "PF=");
        const int r = grab(cmd, "RUN=");
        if (pf == fail_prefill && r == fail_run) { rc = 1; return std::string("boom\n"); }
        char b[768];
        if (pf == corrupt_prefill && r == corrupt_run) {
            std::snprintf(b, sizeof b, "glm prefill: nothing useful here\n");
            return std::string(b);
        }
        const int k = (int)((n + pf - 1) / pf);
        const long long L = ((n + k - 1) / k + 63) / 64 * 64;
        const double base = (double)(k + 2) * (c0 + c1 * (double)L);
        static const double jit[5] = {0.0, 0.004, -0.004, 0.002, -0.002};
        const double ms = base * (1.0 + jit[r % 5]);
        const double pms = (pf == stale_prefill && r == stale_run) ? ms * 60.0 : ms * 1.004;
        std::snprintf(b, sizeof b,
                      "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s), "
                      "%d chunks of %lld tokens | CUDA0 %.1f ms (hop in 300 ms), CUDA1 %.1f ms\n"
                      "prompt_ms=%.1f\n",
                      (long long)n, ms, ms / (double)n, 1000.0 * (double)n / ms, k, L,
                      0.45 * ms, 0.35 * ms, pms);
        return std::string(b);
    }
};

static int g_checks = 0;
static int g_fails = 0;

static void check(bool cond, const char* what) {
    g_checks++;
    if (!cond) {
        g_fails++;
        std::printf("  FAIL: %s\n", what);
    }
}

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static void case_parse() {
    std::printf("[1] parse of the engine line\n");
    Engine e;
    std::string why;
    const std::string full =
        "glm prefill: 21752 tokens in 67700.4 ms (3.11 ms/token, 321 tok/s), 6 chunks of 3648 "
        "tokens | CUDA0 22500 ms (hop in 300 ms), CUDA1 21000 ms, CUDA2 20000 ms";
    check(parse_engine_line(full, e, why), "full line parses");
    check(e.tokens == 21752, "tokens");
    check(near(e.ms, 67700.4, 0.01), "ms");
    check(e.has_rates && near(e.tps, 321.0, 0.01), "tps");
    check(e.has_chunk && e.chunks == 6 && e.chunk_tokens == 3648, "chunks/chunk_tokens");
    check(e.parts.size() == 3, "three parts");
    check(e.parts.size() == 3 && e.parts[0].dev == 0 && near(e.parts[0].ms, 22500.0, 0.01), "part 0");
    check(e.parts.size() == 3 && near(e.parts[0].hop_ms, 300.0, 0.01), "hop of part 0");
    check(e.parts.size() == 3 && e.parts[2].hop_ms < 0.0, "no hop printed -> -1");

    check(parse_engine_line("glm prefill: 6963 tokens in 30210.9 ms, 2 chunks of 3520 tokens", e, why),
          "d226 variant without parentheses parses");
    check(e.has_chunk && e.chunks == 2 && e.chunk_tokens == 3520 && !e.has_rates, "d226 fields");

    check(parse_engine_line("glm prefill: 1000 tokens in 5000.0 ms (5.00 ms/token, 200 tok/s) | "
                            "staged experts: 3 vram, 4 ram", e, why),
          "verbose variant parses");
    check(e.tokens == 1000 && !e.has_chunk && e.parts.empty(), "verbose: no chunk, no parts");
    check(e.has_rates && near(e.tps, 200.0, 0.01), "verbose: rates kept");

    check(parse_engine_line("glm prefill: 900 tokens in 4000.0 ms with 3 decode gaps (10.0 ms of them, 0%)",
                            e, why),
          "decode-gap variant parses");
    check(e.decode_gaps && e.tokens == 900 && !e.has_chunk, "decode-gap fields");

    check(!parse_engine_line("glm decode: 1 tokens in 3 ms", e, why), "foreign line rejected");
    check(!parse_engine_line("glm prefill: 0 tokens in 100.0 ms", e, why), "tokens=0 rejected");
    check(!parse_engine_line("glm prefill: 10 tokens in 0.0 ms", e, why), "ms=0 rejected");
    check(!parse_engine_line("glm prefill: garbage", e, why), "garbage rejected");
}

static void case_median() {
    std::printf("[2] median / spread / MAD\n");
    check(near(median({3.0}), 3.0, 1e-12), "single");
    check(near(median({1.0, 2.0, 3.0}), 2.0, 1e-12), "odd");
    check(near(median({1.0, 2.0, 3.0, 4.0}), 2.5, 1e-12), "even = mean of the two middles");
    check(near(median({4.0, 1.0, 3.0, 2.0}), 2.5, 1e-12), "unsorted input");
    check(near(mad_pct({100.0, 100.0, 100.0}, 100.0), 0.0, 1e-12), "MAD of a constant");
    check(near(mad_pct({98.0, 100.0, 102.0}, 100.0), 2.0, 1e-12), "MAD %");
}

static void case_fit() {
    std::printf("[3] fit c0/c1 against a known model\n");
    Sweep sw;
    sw.o.tokens = 21752;
    for (int pf : {1024, 2048, 4096}) {
        const int k = (int)((21752 + pf - 1) / pf);
        const long long L = ((21752 + k - 1) / k + 63) / 64 * 64;
        const double ms = (double)(k + 2) * (800.0 + 2.1 * (double)L);
        Rec r;
        r.prefill = pf;
        r.e.tokens = 21752;
        r.e.ms = ms;
        r.e.has_chunk = true;
        r.e.chunks = k;
        r.e.chunk_tokens = (int)L;
        r.valid = true;
        sw.recs.push_back(r);
    }
    Fit f = fit_model(sw);
    check(f.ok, "fit solves");
    check(near(f.c0_ms, 800.0, 1.0), "c0 = 800 ms recovered");
    check(near(f.c1_ms_per_tok, 2.1, 0.01), "c1 = 2.1 ms/token recovered");
    check(near(f.rms_pct, 0.0, 1e-6), "residual zero on exact data");
    check(near(f.k_star, std::sqrt(2.0 * 2.1 * 21752.0 / 800.0), 0.01), "k* closed form");
    check(near(f.t_opt, 21752.0 / f.k_star, 1.0), "T_opt = n/k*");

    Sweep one;
    Rec r;
    r.prefill = 4096;
    r.e.tokens = 21752;
    r.e.ms = 60000.0;
    r.e.has_chunk = true;
    r.e.chunks = 6;
    r.e.chunk_tokens = 3648;
    r.valid = true;
    one.recs.push_back(r);
    check(!fit_model(one).ok, "one point -> underdetermined");
}

static Opts fake_opts(const std::vector<int>& pf, int runs, int discard) {
    Opts o;
    o.prefill = pf;
    o.runs = runs;
    o.discard = discard;
    o.tokens = 21752;
    o.write_files = false;
    o.start_cmd = "fake:start PF={PREFILL}";
    o.stop_cmd = "fake:stop PF={PREFILL}";
    o.health_cmd = "fake:health";
    o.bench_cmd = "fake:bench PF={PREFILL} RUN={RUN} N={TOKENS}";
    o.drop_cmd = "fake:drop";
    o.attrib_tol = 0.5;
    return o;
}

static void case_sweep_e2e() {
    std::printf("[4] sweep end to end with a known model (3 configs x 1 discard + 3 runs)\n");
    Opts o = fake_opts({1024, 2048, 4096}, 3, 1);
    FakeExec fx;
    Sweep sw;
    std::string err;
    const int rc = run_sweep(o, fx, sw, err);
    check(rc == 0, "exit code 0 when every measured run is valid");
    int runs = 0, disc = 0;
    for (const Rec& r : sw.recs) { if (r.discard) disc++; else runs++; }
    check(runs == 9, "9 measured run records");
    check(disc == 3, "3 discard records");
    check(sw.sums.size() == 3, "3 summaries");
    bool all_ok = true;
    for (const Summary& s : sw.sums) if (!s.usable || s.n_ok != 3) all_ok = false;
    check(all_ok, "every config has 3 valid measured runs");
    check(sw.fit.ok, "fit ok");
    check(near(sw.fit.c0_ms, 800.0, 2.0), "c0 from the fake model");
    check(near(sw.fit.c1_ms_per_tok, 2.1, 0.02), "c1 from the fake model");
    const int best = sw.winner;
    check(best >= 0 && sw.sums[best].prefill == 2048, "winner is PREFILL 2048 (the fake model's optimum)");
    const std::string j1 = render_jsonl(sw), j2 = render_jsonl(sw);
    check(j1 == j2, "JSONL rendering is deterministic");
    check(j1.find("\"kind\":\"run\"") != std::string::npos, "JSONL has run records");
    check(render_table(sw).find("winner PREFILL=2048") != std::string::npos, "table names the winner");

    // and again from scratch: the whole sweep must land on the same bytes
    Sweep sw2;
    FakeExec fx2;
    run_sweep(o, fx2, sw2, err);
    check(render_jsonl(sw2) == j1, "a repeated sweep produces byte-identical JSONL");
}

static void case_edge() {
    std::printf("[5] edge cases: corrupt line, stale request, failing bench, nothing usable\n");
    Opts o = fake_opts({2048, 4096}, 3, 1);
    FakeExec fx;
    fx.corrupt_prefill = 4096;
    fx.corrupt_run = 3;          // the first measured run of the second configuration
    Sweep sw;
    std::string err;
    int rc = run_sweep(o, fx, sw, err);
    check(rc == 3, "exit code 3 when a measured run is invalid");
    check(sw.sums.size() == 2 && sw.sums[1].n_ok == 2 && sw.sums[1].n_bad == 1, "2 ok / 1 bad");
    check(sw.sums[0].n_ok == 3, "the untouched configuration keeps 3");
    check(sw.fit.ok, "fit survives one missing point (two chunk sizes)");

    Opts o2 = fake_opts({4096}, 2, 0);
    FakeExec fx2;
    fx2.stale_prefill = 4096;
    fx2.stale_run = 1;
    Sweep sw2;
    rc = run_sweep(o2, fx2, sw2, err);
    check(rc == 3, "exit code 3 on a stale line");
    check(sw2.sums[0].n_deducted == 1, "the stale run is counted as an attribution failure");
    check(sw2.sums[0].n_ok == 1, "the other run still counts");

    Opts o3 = fake_opts({4096}, 2, 0);
    FakeExec fx3;
    fx3.fail_prefill = 4096;
    fx3.fail_run = 0;
    Sweep sw3;
    rc = run_sweep(o3, fx3, sw3, err);
    check(rc == 3, "exit code 3 on a failing bench command");
    check(sw3.sums[0].n_ok == 1, "one run survives");

    Opts o4 = fake_opts({4096}, 2, 0);
    FakeExec fx4;
    fx4.corrupt_prefill = 4096;
    fx4.corrupt_run = 0;
    FakeExec* p = &fx4;
    struct AllBad : Exec {
        FakeExec* f;
        std::string run(const std::string& cmd, int& rc) override {
            rc = 0;
            if (cmd.find("fake:bench") == std::string::npos) return std::string();
            return std::string("garbage\n");
        }
    } allbad;
    allbad.f = p;
    Sweep sw4;
    rc = run_sweep(o4, allbad, sw4, err);
    check(rc == 4, "exit code 4 when nothing is usable");
    check(sw4.winner < 0, "no winner without a valid run");
    check(!sw4.fit.ok, "no fit without a valid run");
    check(render_table(sw4).find("winner none") != std::string::npos, "table says: winner none");
}

static void case_shell() {
    std::printf("[6] the real spawn path (popen, stdout capture, exit status)\n");
    ShellExec sh;
    int rc = -1;
    const std::string out = sh.run(
        "printf 'glm prefill: 2048 tokens in 5000.0 ms (2.44 ms/token, 410 tok/s), "
        "1 chunk of 2048 tokens\\nprompt_ms=5010.0\\n'", rc);
    check(rc == 0, "shell command ran");
    Rec r;
    parse_bench_output(out, r);
    check(r.valid, "line captured through popen parses");
    check(r.e.tokens == 2048 && near(r.e.ms, 5000.0, 0.01), "fields through popen");
    check(near(r.prompt_ms, 5010.0, 0.01), "prompt_ms captured");
    int rc2 = -1;
    sh.run("exit 7", rc2);
    check(rc2 == 7, "exit status is propagated (a failed start must not look green)");
}

static int selftest() {
    std::printf("prefill sweep driver — self test\n");
    case_parse();
    case_median();
    case_fit();
    case_sweep_e2e();
    case_edge();
    case_shell();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    if (g_fails) {
        std::printf("SELFTEST FAILED\n");
        return 1;
    }
    std::printf("SELFTEST ok (6 cases)\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------
// usage
// ---------------------------------------------------------------------------------------------

static void usage(const char* argv0) {
    std::printf(
        "usage: %s [--selftest]\n"
        "       %s --bench-cmd CMD [options]\n"
        "\n"
        "  --prefill 1024,2048,4096   chunk sizes to sweep (default 4096)\n"
        "  --tokens 21752             target prompt length in tokens\n"
        "  --runs 6 --discard 4       measured runs / discarded warm-ups per configuration\n"
        "  --chars-per-token 3.7      prompt length calibration (the engine prints the real count)\n"
        "  --start-cmd CMD            start the engine; placeholders {PREFILL} {TOKENS} {PROMPT}\n"
        "  --stop-cmd CMD             stop the engine\n"
        "  --health-cmd CMD           polled every 2 s until rc=0 (e.g. curl -fsS 127.0.0.1:8081/health)\n"
        "  --bench-cmd CMD            MUST print the engine-log delta of one request, plus\n"
        "                             optionally 'prompt_ms=<timings.prompt_ms>' on its own line\n"
        "  --drop-cmd CMD             run before every measured run (default: drop_caches; '' disables)\n"
        "  --attrib-tol 0.5           prompt_ms vs engine line, relative; above this the run is invalid\n"
        "  --out DIR                  default sweep-out (writes prompt.txt, sweep.jsonl, table.txt)\n"
        "  --label NAME               nonce prefix for the prompt (default prefill)\n"
        "  --health-timeout S         default 240\n"
        "\n"
        "exit: 0 all valid | 3 some measured run invalid | 4 nothing usable | 2 usage\n",
        argv0, argv0);
}

}  // namespace pfsw

int main(int argc, char** argv) {
    using namespace pfsw;
    if (argc < 2) { usage(argv[0]); return 2; }
    if (std::strcmp(argv[1], "--selftest") == 0) return selftest();

    Opts o;
    auto need = [&](int i) { if (i + 1 >= argc) { usage(argv[0]); std::exit(2); } };
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto val = [&]() -> const char* { need(i); return argv[++i]; };
        if (!std::strcmp(a, "--prefill")) {
            o.prefill.clear();
            std::string list = val();
            size_t pos = 0;
            while (pos <= list.size()) {
                size_t c = list.find(',', pos);
                std::string part = list.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
                if (!part.empty()) o.prefill.push_back(std::atoi(part.c_str()));
                if (c == std::string::npos) break;
                pos = c + 1;
            }
        } else if (!std::strcmp(a, "--tokens")) {
            o.tokens = std::atoll(val());
        } else if (!std::strcmp(a, "--runs")) {
            o.runs = std::atoi(val());
        } else if (!std::strcmp(a, "--discard")) {
            o.discard = std::atoi(val());
        } else if (!std::strcmp(a, "--chars-per-token")) {
            o.chars_per_token = std::atof(val());
        } else if (!std::strcmp(a, "--start-cmd")) {
            o.start_cmd = val();
        } else if (!std::strcmp(a, "--stop-cmd")) {
            o.stop_cmd = val();
        } else if (!std::strcmp(a, "--health-cmd")) {
            o.health_cmd = val();
        } else if (!std::strcmp(a, "--bench-cmd")) {
            o.bench_cmd = val();
        } else if (!std::strcmp(a, "--drop-cmd")) {
            o.drop_cmd = val();
        } else if (!std::strcmp(a, "--attrib-tol")) {
            o.attrib_tol = std::atof(val());
        } else if (!std::strcmp(a, "--out")) {
            o.out_dir = val();
        } else if (!std::strcmp(a, "--jsonl")) {
            o.jsonl_path = val();
        } else if (!std::strcmp(a, "--label")) {
            o.label = val();
        } else if (!std::strcmp(a, "--health-timeout")) {
            o.health_timeout_s = std::atoi(val());
        } else {
            std::printf("unknown argument: %s\n", a);
            usage(argv[0]);
            return 2;
        }
    }
    if (o.bench_cmd.empty()) {
        std::printf("--bench-cmd is required (see usage; the driver never invents a request)\n");
        return 2;
    }
    if (o.prefill.empty() || o.runs < 1 || o.tokens < 256) {
        std::printf("refusing: empty prefill list, runs < 1, or tokens < 256\n");
        return 2;
    }
    std::string cmdline = "kernel";
    for (int i = 1; i < argc; ++i) cmdline += std::string(" ") + argv[i];

    ::mkdir(o.out_dir.c_str(), 0777);
    if (o.jsonl_path.empty()) o.jsonl_path = o.out_dir + "/sweep.jsonl";
    if (o.table_path.empty()) o.table_path = o.out_dir + "/table.txt";

    ShellExec ex;
    Sweep sw;
    std::string err;
    const int rc = run_sweep(o, ex, sw, err);
    const std::string table = render_table(sw);
    const std::string jsonl = render_jsonl(sw);
    std::printf("%s", table.c_str());
    if (!err.empty()) std::printf("error: %s\n", err.c_str());
    std::string werr;
    if (!write_text(o.jsonl_path, jsonl, werr)) std::printf("error: %s\n", werr.c_str());
    if (!write_text(o.table_path, table, werr)) std::printf("error: %s\n", werr.c_str());
    if (!write_text(o.out_dir + "/invocation.txt", cmdline + "\n", werr))
        std::printf("error: %s\n", werr.c_str());
    std::printf("wrote %s and %s\n", o.jsonl_path.c_str(), o.table_path.c_str());
    return rc;
}
