// A024 w1 — critical-path analyser for a prefill chunk timeline (variant a)
//
// WHAT THIS IS
//   A host-side tool (no device code, built with the standard hipcc recipe so the pipeline gate
//   accepts it).  It reads a per-event timeline of one prefill chunk as JSONL
//
//       {"id":"L07.copy.3","name":"copy","engine":"copy","start":812.4,"end":823.9,
//        "deps":["L07.ring.3","L07.copy.2"]}
//
//   builds the dependency DAG, and answers three questions the four counters in glm_prefill.cu
//   (wall / copies / ring wait / mixer windows) cannot answer, because they overlap and are not
//   a graph:
//
//     1  which chain of events explains the chunk's wall (the critical path),
//     2  top-3 contributors on that chain, by measured time,
//     3  the largest possible saving when ONE dependency is removed (upper bound: only the
//        dependency is cut, the resource that created it is not modelled — that is variant b).
//
//   Slack per node = min(start of its successors) - end of the node; for a node without
//   successors: makespan - end.  A node with slack 0 and no idle on entry is on the critical path
//   ("could not have been longer without moving the wall, and could not have started earlier").
//
// BUILD (on the box, the laptop has no hipcc)
//   hipcc -O3 --offload-arch=gfx906 -ffp-contract=off --save-temps -c kernel.hip -o kernel.o
//   hipcc -O3 --offload-arch=gfx906 -ffp-contract=off kernel.hip -o a024
//   ./a024 --selftest              -> must print "SELFTEST ok" and exit 0
//   ./a024 timeline.jsonl          -> human report
//   ./a024 --json --all-edges timeline.jsonl
//
// NO WEIGHTS ARE TOUCHED, NO GPU IS USED.  Deterministic: identical input -> identical bytes
// (every sort has an explicit tie-break, every number is printed with %.3f/%.6f).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <limits>
#include <chrono>

// ---------------------------------------------------------------- phase timing (--time)
static bool g_timing = false;
static double g_phase_us[6] = {0, 0, 0, 0, 0, 0};   // 0 parse, 1 build, 2 cpm, 3 chain, 4 groups, 5 sweep
static std::chrono::steady_clock::time_point g_t0;
static void tick() { g_t0 = std::chrono::steady_clock::now(); }
static void tock(int slot) {
    if (!g_timing) return;
    g_phase_us[slot] += std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - g_t0).count();
}

// ---------------------------------------------------------------- events

struct Event {
    std::string id, name, engine;
    double start = 0.0, end = 0.0;
    std::vector<std::string> deps;
    int line = 0;
};

// ---------------------------------------------------------------- minimal JSONL reader
// Only the fixed schema above is supported (string / number / array-of-strings for "deps").
// Anything else is skipped, so an added field in the writer never breaks the tool.

struct Cur { const char* p; const char* e; };

static void skip_ws(Cur& c) { while (c.p < c.e && (*c.p == ' ' || *c.p == '\t' || *c.p == '\r' || *c.p == '\n')) ++c.p; }

static bool parse_string(Cur& c, std::string& out) {
    skip_ws(c);
    if (c.p >= c.e || *c.p != '"') return false;
    ++c.p;
    out.clear();
    while (c.p < c.e) {
        const char ch = *c.p++;
        if (ch == '"') return true;
        if (ch == '\\' && c.p < c.e) {
            const char esc = *c.p++;
            switch (esc) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                default: out.push_back(esc); break;
            }
            continue;
        }
        out.push_back(ch);
    }
    return false;   // unterminated
}

static bool parse_number(Cur& c, double& out) {
    skip_ws(c);
    if (c.p >= c.e) return false;
    char* endp = nullptr;
    const double v = std::strtod(c.p, &endp);
    if (endp == c.p) return false;
    out = v;
    c.p = endp;
    return true;
}

// skip an arbitrary JSON value (kept for fields the writer may add later)
static bool skip_value(Cur& c, int depth = 0) {
    if (depth > 32) return false;
    skip_ws(c);
    if (c.p >= c.e) return false;
    if (*c.p == '"') { std::string s; return parse_string(c, s); }
    if (*c.p == '{' || *c.p == '[') {
        const char open = *c.p, close = (open == '{') ? '}' : ']';
        ++c.p;
        for (;;) {
            skip_ws(c);
            if (c.p >= c.e) return false;
            if (*c.p == close) { ++c.p; return true; }
            if (*c.p == ',') { ++c.p; continue; }
            if (open == '{') {
                std::string k;
                if (!parse_string(c, k)) return false;
                skip_ws(c);
                if (c.p >= c.e || *c.p != ':') return false;
                ++c.p;
                if (!skip_value(c, depth + 1)) return false;
            } else {
                if (!skip_value(c, depth + 1)) return false;
            }
        }
    }
    // number / true / false / null
    while (c.p < c.e && *c.p != ',' && *c.p != '}' && *c.p != ']') ++c.p;
    return true;
}

// returns 1 ok, 0 skipped/not an object, -1 malformed
static int parse_event_line(const std::string& line, Event& ev, int lineno) {
    Cur c{line.c_str(), line.c_str() + line.size()};
    skip_ws(c);
    if (c.p >= c.e) return 0;          // empty line: skipped
    if (*c.p != '{') return -1;        // something else: an error, not silence
    ++c.p;
    bool has_id = false, has_start = false, has_end = false;
    ev = Event();
    ev.line = lineno;
    for (;;) {
        skip_ws(c);
        if (c.p >= c.e) return -1;
        if (*c.p == '}') { ++c.p; break; }
        if (*c.p == ',') { ++c.p; continue; }
        std::string key;
        if (!parse_string(c, key)) return -1;
        skip_ws(c);
        if (c.p >= c.e || *c.p != ':') return -1;
        ++c.p;
        skip_ws(c);
        if (key == "id") {
            if (!parse_string(c, ev.id)) return -1;
            has_id = true;
        } else if (key == "name") {
            if (!parse_string(c, ev.name)) return -1;
        } else if (key == "engine") {
            if (!parse_string(c, ev.engine)) return -1;
        } else if (key == "start") {
            if (!parse_number(c, ev.start)) return -1;
            has_start = true;
        } else if (key == "end") {
            if (!parse_number(c, ev.end)) return -1;
            has_end = true;
        } else if (key == "deps") {
            skip_ws(c);
            if (c.p >= c.e || *c.p != '[') return -1;
            ++c.p;
            for (;;) {
                skip_ws(c);
                if (c.p >= c.e) return -1;
                if (*c.p == ']') { ++c.p; break; }
                if (*c.p == ',') { ++c.p; continue; }
                std::string d;
                if (!parse_string(c, d)) return -1;
                ev.deps.push_back(d);
            }
        } else {
            if (!skip_value(c)) return -1;
        }
    }
    if (!has_id || !has_start || !has_end) return -1;
    if (ev.name.empty()) ev.name = ev.id;
    return 1;
}

// ---------------------------------------------------------------- graph + analysis

struct Graph {
    std::vector<Event> ev;
    std::unordered_map<std::string, int> idx;
    std::vector<std::vector<int>> pred, succ;
    std::vector<int> topo;
    int n_dup = 0, n_unknown = 0, n_violation = 0, n_badline = 0, n_blank = 0, n_eng_edges = 0;
    bool cyclic = false;
    std::vector<int> cycle_nodes;

    std::vector<double> dur, ready, idle, slack;

    // model numbers (dependency-only, no measured start)
    std::vector<double> est, eft;
    double model_makespan = 0.0;
    double makespan = 0.0;          // measured: max end
    double min_start = 0.0;
};

static bool build_graph(Graph& g, const std::vector<Event>& in, bool serial_engines = true) {
    g.ev.clear();
    g.idx.clear();
    g.ev.reserve(in.size());
    g.n_eng_edges = 0;
    for (const auto& e : in) {
        auto it = g.idx.find(e.id);
        if (it != g.idx.end()) { ++g.n_dup; continue; }
        g.idx.emplace(e.id, (int)g.ev.size());
        g.ev.push_back(e);
    }
    const int n = (int)g.ev.size();
    g.pred.assign(n, {});
    g.succ.assign(n, {});
    auto by_id = [&](int a, int b) { return g.ev[a].id < g.ev[b].id; };
    for (int i = 0; i < n; ++i) {
        for (const auto& d : g.ev[i].deps) {
            auto it = g.idx.find(d);
            if (it == g.idx.end()) { ++g.n_unknown; continue; }
            const int p = it->second;
            if (p == i) { ++g.n_violation; continue; }        // self dependency: not a graph edge
            if (g.ev[p].end > g.ev[i].start + 1e-9) ++g.n_violation;   // ends after the successor starts
            g.pred[i].push_back(p);
            g.succ[p].push_back(i);
        }
    }

    // Serial-engine inference (on by default, `--no-serial` turns it off).
    // A chunk timeline has lanes: the copy lane, the host lane, the compute stream.  Two events of
    // the same lane that do not overlap are one after the other whether or not the writer declared
    // that edge.  Without this edge a "what if this dependency were removed" answer would let a
    // node jump to the chunk origin and report a saving that no resource could ever deliver.
    // Two events of the same engine that DO overlap are treated as concurrent (more than one lane
    // under that label) and are not chained.
    if (serial_engines) {
        std::unordered_map<std::string, std::vector<int>> lanes;
        for (int i = 0; i < n; ++i) lanes[g.ev[i].engine.empty() ? g.ev[i].name : g.ev[i].engine].push_back(i);
        for (auto& kv : lanes) {
            std::vector<int>& v = kv.second;
            std::sort(v.begin(), v.end(), [&](int a, int b) {
                if (g.ev[a].start != g.ev[b].start) return g.ev[a].start < g.ev[b].start;
                if (g.ev[a].end != g.ev[b].end) return g.ev[a].end < g.ev[b].end;
                return g.ev[a].id < g.ev[b].id; });
            for (size_t k = 1; k < v.size(); ++k) {
                const int p = v[k - 1], c = v[k];
                if (g.ev[p].end > g.ev[c].start + 1e-9) continue;    // overlap -> concurrent
                bool dup = false;
                for (int q : g.pred[c]) if (q == p) { dup = true; break; }
                if (dup) continue;
                g.pred[c].push_back(p);
                g.succ[p].push_back(c);
                ++g.n_eng_edges;
            }
        }
    }
    // deterministic order of edges (id order), so every later pass is reproducible
    for (int i = 0; i < n; ++i) {
        std::sort(g.pred[i].begin(), g.pred[i].end(), by_id);
        std::sort(g.succ[i].begin(), g.succ[i].end(), by_id);
    }

    // Kahn — a plain LIFO over the node order; any valid topological order will do and this one
    // depends only on the input file, so reruns are byte-identical.
    std::vector<int> indeg(n);
    for (int i = 0; i < n; ++i) indeg[i] = (int)g.pred[i].size();
    g.topo.clear();
    g.topo.reserve(n);
    for (int i = 0; i < n; ++i) if (indeg[i] == 0) g.topo.push_back(i);
    for (size_t k = 0; k < g.topo.size(); ++k) {
        for (int s : g.succ[g.topo[k]])
            if (--indeg[s] == 0) g.topo.push_back(s);
    }
    if ((int)g.topo.size() != n) {
        g.cyclic = true;
        for (int i = 0; i < n; ++i) if (indeg[i] > 0) g.cycle_nodes.push_back(i);
        std::sort(g.cycle_nodes.begin(), g.cycle_nodes.end(), [&](int a, int b) { return g.ev[a].id < g.ev[b].id; });
        return false;
    }

    // durations, measured makespan, ready times, slack
    g.dur.assign(n, 0.0);
    g.ready.assign(n, 0.0);
    g.idle.assign(n, 0.0);
    g.slack.assign(n, 0.0);
    g.makespan = 0.0;
    g.min_start = n ? std::numeric_limits<double>::infinity() : 0.0;
    for (int i = 0; i < n; ++i) {
        g.dur[i] = g.ev[i].end - g.ev[i].start;
        if (g.dur[i] < 0) g.dur[i] = 0.0;              // defensive; violations are counted above
        g.makespan = std::max(g.makespan, g.ev[i].end);
        g.min_start = std::min(g.min_start, g.ev[i].start);
    }
    for (int i : g.topo) {
        double r = g.ev[i].start;
        if (!g.pred[i].empty()) {
            r = 0.0;
            for (int p : g.pred[i]) r = std::max(r, g.ev[p].end);
        }
        g.ready[i] = r;
        g.idle[i] = g.ev[i].start - r;                 // > 0: the node sat idle after its deps were done
    }
    for (int i = n - 1; i >= 0; --i) {
        const int v = g.topo[i];
        double lim = g.makespan;
        for (int s : g.succ[v]) lim = std::min(lim, g.ev[s].start);
        g.slack[v] = lim - g.ev[v].end;                // > 0: room to grow; 0: on the path
    }

    // dependency-only makespan: the model the edge sweep is comparable to.  A node without
    // predecessors may start at the chunk's origin (we have no constraint saying later), every
    // other node starts at the earliest finish of its dependencies.  This is a LOWER bound of the
    // measured wall; whatever the measured wall has above it is not explained by the declared
    // dependencies and is reported as `unexplained`.
    g.est.assign(n, 0.0);
    g.eft.assign(n, 0.0);
    g.model_makespan = 0.0;
    for (int i : g.topo) {
        double s;
        if (g.pred[i].empty()) s = g.min_start;
        else { s = 0.0; for (int p : g.pred[i]) s = std::max(s, g.eft[p]); }
        g.est[i] = s;
        g.eft[i] = s + g.dur[i];
        g.model_makespan = std::max(g.model_makespan, g.eft[i]);
    }
    return true;
}

struct ChainNode { int i; double dur, start, end, slack, idle; };

struct Analysis {
    bool ok = false;
    double makespan = 0.0, model_makespan = 0.0, unexplained = 0.0;
    std::vector<int> chain;             // in time order
    int n_zero_slack = 0;
    // grouped contributions on the chain
    struct Group { std::string key; double ms = 0.0; int n = 0; };
    std::vector<Group> top3_engine, top3_name;
    // sweep
    struct Cut { int from, to; double saving; };
    std::vector<Cut> cuts;              // sorted by saving desc
    double best_saving = 0.0;
    int n_cuts_tested = 0;
};

static const double EPS = 1e-9;

static double makespan_without(const Graph& g, int cut_from, int cut_to) {
    const int n = (int)g.ev.size();
    std::vector<double> eft(n, 0.0);
    double ms = 0.0;
    for (int i : g.topo) {
        double s;
        bool any = false;
        s = 0.0;
        for (int p : g.pred[i]) {
            if (p == cut_from && i == cut_to) continue;
            s = std::max(s, eft[p]);
            any = true;
        }
        if (!any) s = g.min_start;
        eft[i] = s + g.dur[i];
        ms = std::max(ms, eft[i]);
    }
    return ms;
}

static bool analyse(Graph& g, Analysis& a, bool sweep_all_edges) {
    tick();
    a = Analysis();
    if (g.cyclic) return false;
    const int n = (int)g.ev.size();
    a.makespan = g.makespan;
    a.model_makespan = g.model_makespan;
    a.unexplained = g.makespan - g.model_makespan;

    std::vector<char> crit(n, 0);
    for (int i = 0; i < n; ++i) {
        if (std::fabs(g.slack[i]) <= 1e-6 && std::fabs(g.idle[i]) <= 1e-6) { crit[i] = 1; ++a.n_zero_slack; }
    }

    tock(2);
    tick();
    // longest zero-slack dependent chain, weighted by measured duration
    std::vector<double> len(n, 0.0);
    std::vector<int> prev(n, -1);
    int best = -1;
    for (int i : g.topo) {
        len[i] = g.dur[i];
        for (int p : g.pred[i]) {
            if (!crit[p] || !crit[i]) continue;
            if (std::fabs(g.ev[p].end - g.ev[i].start) > 1e-6) continue;      // no idle between them
            if (len[p] + g.dur[i] > len[i] + EPS) { len[i] = len[p] + g.dur[i]; prev[i] = p; }
        }
        if (crit[i] && (best < 0 || len[i] > len[best] + EPS ||
                        (std::fabs(len[i] - len[best]) <= EPS && g.ev[i].id < g.ev[best].id)))
            best = i;
    }
    if (best >= 0) {
        for (int v = best; v >= 0; v = prev[v]) a.chain.push_back(v);
        std::reverse(a.chain.begin(), a.chain.end());
    }

    tock(3);
    tick();
    // grouped contribution
    {
        std::unordered_map<std::string, int> slot;
        for (int i : a.chain) {
            const std::string k = g.ev[i].engine.empty() ? g.ev[i].name : g.ev[i].engine;
            int s;
            auto it = slot.find(k);
            if (it == slot.end()) { s = (int)a.top3_engine.size(); slot.emplace(k, s);
                a.top3_engine.push_back(Analysis::Group{k, 0.0, 0}); }
            else s = it->second;
            a.top3_engine[s].ms += g.dur[i];
            a.top3_engine[s].n++;
        }
        std::sort(a.top3_engine.begin(), a.top3_engine.end(), [](const Analysis::Group& x, const Analysis::Group& y) {
            if (std::fabs(x.ms - y.ms) > EPS) return x.ms > y.ms;
            return x.key < y.key; });
        if (a.top3_engine.size() > 3) a.top3_engine.resize(3);
    }
    {
        std::unordered_map<std::string, int> slot;
        for (int i : a.chain) {
            const std::string k = g.ev[i].name;
            int s;
            auto it = slot.find(k);
            if (it == slot.end()) { s = (int)a.top3_name.size(); slot.emplace(k, s);
                a.top3_name.push_back(Analysis::Group{k, 0.0, 0}); }
            else s = it->second;
            a.top3_name[s].ms += g.dur[i];
            a.top3_name[s].n++;
        }
        std::sort(a.top3_name.begin(), a.top3_name.end(), [](const Analysis::Group& x, const Analysis::Group& y) {
            if (std::fabs(x.ms - y.ms) > EPS) return x.ms > y.ms;
            return x.key < y.key; });
        if (a.top3_name.size() > 3) a.top3_name.resize(3);
    }

    tock(4);
    tick();
    // edge sweep: every edge of the chain, plus (optionally) every edge with zero-slack target
    std::vector<std::pair<int,int>> edges;
    if (sweep_all_edges) {
        for (int i = 0; i < n; ++i) for (int p : g.pred[i]) edges.push_back({p, i});
    } else {
        for (size_t k = 1; k < a.chain.size(); ++k) edges.push_back({a.chain[k-1], a.chain[k]});
    }
    for (const auto& e : edges) {
        const double ms = makespan_without(g, e.first, e.second);
        Analysis::Cut c;
        c.from = e.first; c.to = e.second;
        c.saving = g.model_makespan - ms;
        if (c.saving < -1e-9) c.saving = 0.0;
        a.cuts.push_back(c);
        ++a.n_cuts_tested;
    }
    std::sort(a.cuts.begin(), a.cuts.end(), [&](const Analysis::Cut& x, const Analysis::Cut& y) {
        if (std::fabs(x.saving - y.saving) > EPS) return x.saving > y.saving;
        if (g.ev[x.from].id != g.ev[y.from].id) return g.ev[x.from].id < g.ev[y.from].id;
        return g.ev[x.to].id < g.ev[y.to].id; });
    if (!a.cuts.empty()) a.best_saving = a.cuts.front().saving;

    tock(5);
    a.ok = true;
    return true;
}

// ---------------------------------------------------------------- reading a file

static bool read_events(const std::string& path, std::vector<Event>& out, Graph& g) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "a024: cannot open %s\n", path.c_str()); return false; }
    std::string line;
    char buf[65536];
    int lineno = 0;
    while (std::fgets(buf, sizeof buf, f)) {
        ++lineno;
        line.assign(buf);
        Event e;
        const int r = parse_event_line(line, e, lineno);
        if (r == 1) out.push_back(e);
        else if (r == 0) ++g.n_blank;
        else { ++g.n_badline; std::fprintf(stderr, "a024: line %d not a valid event object\n", lineno); }
    }
    std::fclose(f);
    return true;
}

// ---------------------------------------------------------------- output

static void print_report(const Graph& g, const Analysis& a, const char* path) {
    std::printf("A024 critical-path analyser — %s\n", path ? path : "(memory)");
    int nedges = 0;
    for (size_t i = 0; i < g.pred.size(); ++i) nedges += (int)g.pred[i].size();
    std::printf("events %d  edges %d (of them %d inferred lane edges)  dup-id %d  unknown-dep %d  "
                "violations %d  bad-lines %d\n",
                (int)g.ev.size(), nedges, g.n_eng_edges, g.n_dup, g.n_unknown, g.n_violation, g.n_badline);
    std::printf("makespan %.3f ms   dependency-bound %.3f ms   unexplained %.3f ms\n",
                a.makespan, a.model_makespan, a.unexplained);
    double sum = 0.0;
    for (int i : a.chain) sum += g.dur[i];
    std::printf("critical chain %d nodes, sum %.3f ms (%.1f %% of makespan), slack==0 nodes %d\n",
                (int)a.chain.size(), sum, a.makespan > 0 ? 100.0 * sum / a.makespan : 0.0, a.n_zero_slack);
    std::printf("\n  chain (time order):\n");
    for (size_t k = 0; k < a.chain.size(); ++k) {
        const int i = a.chain[k];
        std::printf("  %4zu %-24s %-9s %10.3f -> %10.3f  %8.3f ms  slack %.3f\n",
                    k + 1, g.ev[i].name.c_str(), g.ev[i].engine.c_str(), g.ev[i].start, g.ev[i].end,
                    g.dur[i], g.slack[i]);
    }
    std::printf("\n  top-3 by engine on the chain:\n");
    for (const auto& x : a.top3_engine)
        std::printf("    %-12s %9.3f ms  (%5.1f %%)  %d events\n", x.key.c_str(), x.ms,
                    a.makespan > 0 ? 100.0 * x.ms / a.makespan : 0.0, x.n);
    std::printf("  top-3 by event name on the chain:\n");
    for (const auto& x : a.top3_name)
        std::printf("    %-16s %9.3f ms  (%5.1f %%)  %d events\n", x.key.c_str(), x.ms,
                    a.makespan > 0 ? 100.0 * x.ms / a.makespan : 0.0, x.n);
    std::printf("\n  max saving if ONE dependency is removed (upper bound, resource not modelled):\n");
    const size_t lim = a.cuts.size() < 5 ? a.cuts.size() : 5;
    for (size_t k = 0; k < lim; ++k) {
        const auto& c = a.cuts[k];
        std::printf("    %-28s -> %-28s  %9.3f ms\n", g.ev[c.from].id.c_str(), g.ev[c.to].id.c_str(), c.saving);
    }
    if (a.cuts.empty()) std::printf("    (no chain edges)\n");
}

static void print_json(const Graph& g, const Analysis& a, const char* path) {
    int nedges = 0;
    for (size_t i = 0; i < g.pred.size(); ++i) nedges += (int)g.pred[i].size();
    double sum = 0.0;
    for (int i : a.chain) sum += g.dur[i];
    std::printf("{\"file\":\"%s\",\"events\":%d,\"edges\":%d,\"lane_edges\":%d,\"dup_id\":%d,\"unknown_dep\":%d,"
                "\"violations\":%d,\"bad_lines\":%d,\"makespan_ms\":%.3f,\"dependency_bound_ms\":%.3f,"
                "\"unexplained_ms\":%.3f,\"chain_sum_ms\":%.3f,\"chain_nodes\":%d,\"zero_slack_nodes\":%d,\n",
                path ? path : "", (int)g.ev.size(), nedges, g.n_eng_edges, g.n_dup, g.n_unknown, g.n_violation, g.n_badline,
                a.makespan, a.model_makespan, a.unexplained, sum, (int)a.chain.size(), a.n_zero_slack);
    std::printf(" \"chain\":[");
    for (size_t k = 0; k < a.chain.size(); ++k) {
        const int i = a.chain[k];
        if (k) std::printf(",");
        std::printf("\n  {\"id\":\"%s\",\"name\":\"%s\",\"engine\":\"%s\",\"start_ms\":%.3f,\"end_ms\":%.3f,"
                    "\"dur_ms\":%.3f,\"slack_ms\":%.3f,\"idle_ms\":%.3f}",
                    g.ev[i].id.c_str(), g.ev[i].name.c_str(), g.ev[i].engine.c_str(),
                    g.ev[i].start, g.ev[i].end, g.dur[i], g.slack[i], g.idle[i]);
    }
    std::printf("],\n \"top3_engine\":[");
    for (size_t k = 0; k < a.top3_engine.size(); ++k) {
        if (k) std::printf(",");
        std::printf("{\"key\":\"%s\",\"ms\":%.3f,\"n\":%d}", a.top3_engine[k].key.c_str(),
                    a.top3_engine[k].ms, a.top3_engine[k].n);
    }
    std::printf("],\n \"top3_name\":[");
    for (size_t k = 0; k < a.top3_name.size(); ++k) {
        if (k) std::printf(",");
        std::printf("{\"key\":\"%s\",\"ms\":%.3f,\"n\":%d}", a.top3_name[k].key.c_str(),
                    a.top3_name[k].ms, a.top3_name[k].n);
    }
    std::printf("],\n \"max_saving_ms\":%.3f,\n \"cuts\":[", a.best_saving);
    for (size_t k = 0; k < a.cuts.size(); ++k) {
        if (k) std::printf(",");
        std::printf("\n  {\"from\":\"%s\",\"to\":\"%s\",\"saving_ms\":%.3f}",
                    g.ev[a.cuts[k].from].id.c_str(), g.ev[a.cuts[k].to].id.c_str(), a.cuts[k].saving);
    }
    std::printf("]}\n");
}

// ---------------------------------------------------------------- selftest

static std::vector<Event> evs_from_text(const std::string& text, int& bad, int& blank) {
    std::vector<Event> out;
    bad = 0; blank = 0;
    size_t pos = 0;
    int lineno = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        ++lineno;
        Event e;
        const int r = parse_event_line(line, e, lineno);
        if (r == 1) out.push_back(e);
        else if (r == 0) ++blank;
        else ++bad;
    }
    return out;
}

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

// one synthetic prefill chunk with the d232 shape: 45 layers, per layer one mixer window on the
// compute stream, one ring wait and the layer's copies on the copy lane.  Hypothesis (it is a
// hypothesis, not a measurement): the ring wait of layer i overlaps the mixer window of layer i,
// and the copy can only start when BOTH are done.
static std::string synth_chunk(int layers, double win_ms, double ring_ms, double copy_ms, double lead_ms) {
    std::string s;
    char b[512];
    double t = 0.0;
    std::snprintf(b, sizeof b, "{\"id\":\"lead\",\"name\":\"dense+attention\",\"engine\":\"compute\","
                               "\"start\":0,\"end\":%.6f,\"deps\":[]}\n", lead_ms);
    s += b;
    t = lead_ms;
    std::string prev = "lead";
    for (int l = 0; l < layers; ++l) {
        char idw[32], idr[32], idc[32];
        std::snprintf(idw, sizeof idw, "w%02d", l);
        std::snprintf(idr, sizeof idr, "r%02d", l);
        std::snprintf(idc, sizeof idc, "c%02d", l);
        // window: starts at t, runs win_ms; ring wait starts at t, runs ring_ms
        std::snprintf(b, sizeof b,
                      "{\"id\":\"%s\",\"name\":\"mixer_window\",\"engine\":\"mixer\",\"start\":%.6f,\"end\":%.6f,\"deps\":[\"%s\"]}\n",
                      idw, t, t + win_ms, prev.c_str());
        s += b;
        std::snprintf(b, sizeof b,
                      "{\"id\":\"%s\",\"name\":\"ring_wait\",\"engine\":\"copy\",\"start\":%.6f,\"end\":%.6f,\"deps\":[\"%s\"]}\n",
                      idr, t, t + ring_ms, prev.c_str());
        s += b;
        const double cstart = t + std::max(win_ms, ring_ms);
        std::snprintf(b, sizeof b,
                      "{\"id\":\"%s\",\"name\":\"copy\",\"engine\":\"copy\",\"start\":%.6f,\"end\":%.6f,\"deps\":[\"%s\",\"%s\"]}\n",
                      idc, cstart, cstart + copy_ms, idw, idr);
        s += b;
        t = cstart + copy_ms;
        prev = idc;
    }
    return s;
}

static int selftest() {
    int fails = 0, cases = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("  %-58s %s\n", what, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    };

    // ---- case 1: plain chain, nothing to optimise
    {
        ++cases;
        std::printf("case 1: chain A->B->C\n");
        const std::string txt =
            "{\"id\":\"A\",\"name\":\"a\",\"engine\":\"copy\",\"start\":0,\"end\":1,\"deps\":[]}\n"
            "{\"id\":\"B\",\"name\":\"b\",\"engine\":\"compute\",\"start\":1,\"end\":3,\"deps\":[\"A\"]}\n"
            "{\"id\":\"C\",\"name\":\"c\",\"engine\":\"compute\",\"start\":3,\"end\":4,\"deps\":[\"B\"]}\n";
        int bad = 0, blank = 0;
        Graph g; build_graph(g, evs_from_text(txt, bad, blank));
        Analysis a; analyse(g, a, false);
        check("makespan 4 ms", near(a.makespan, 4.0, 1e-9));
        check("model makespan 4 ms", near(a.model_makespan, 4.0, 1e-9));
        check("chain has 3 nodes", a.chain.size() == 3);
        check("chain order A,B,C", a.chain.size() == 3 && g.ev[a.chain[0]].id == "A" &&
                                   g.ev[a.chain[1]].id == "B" && g.ev[a.chain[2]].id == "C");
        check("all three have slack 0", a.n_zero_slack == 3);
        // the dependency-free bound: without A->B, B may start at the chunk origin, so 1 ms
        check("cut A->B gives the 1 ms dependency-free bound", near(a.best_saving, 1.0, 1e-9));
    }

    // ---- case 2: fork/join, one branch has float
    {
        ++cases;
        std::printf("case 2: fork/join (slack on a short branch)\n");
        const std::string txt =
            "{\"id\":\"A\",\"name\":\"a\",\"engine\":\"copy\",\"start\":0,\"end\":2,\"deps\":[]}\n"
            "{\"id\":\"D\",\"name\":\"d\",\"engine\":\"host\",\"start\":0,\"end\":1.5,\"deps\":[]}\n"
            "{\"id\":\"C\",\"name\":\"c\",\"engine\":\"compute\",\"start\":2,\"end\":5,\"deps\":[\"A\",\"D\"]}\n";
        int bad = 0, blank = 0;
        Graph g; build_graph(g, evs_from_text(txt, bad, blank));
        Analysis a; analyse(g, a, false);
        const int iD = g.idx["D"];
        check("makespan 5 ms", near(a.makespan, 5.0, 1e-9));
        check("D has 0.5 ms slack (2.0 - 1.5)", near(g.slack[iD], 0.5, 1e-9));
        check("D is not on the chain", std::find(a.chain.begin(), a.chain.end(), iD) == a.chain.end());
        // only the chain edge A->C is swept; cutting it leaves D, so C starts at 1.5 -> 0.5 ms
        check("cutting A->C saves exactly D's 0.5 ms", near(a.best_saving, 0.5, 1e-9) &&
              !a.cuts.empty() && g.ev[a.cuts[0].from].id == "A" && g.ev[a.cuts[0].to].id == "C");
    }

    // ---- case 3 (adversarial): dependency cycle must be reported, never hang
    {
        ++cases;
        std::printf("case 3 (adversarial): cycle A->B->A\n");
        const std::string txt =
            "{\"id\":\"A\",\"name\":\"a\",\"engine\":\"copy\",\"start\":0,\"end\":1,\"deps\":[\"B\"]}\n"
            "{\"id\":\"B\",\"name\":\"b\",\"engine\":\"compute\",\"start\":1,\"end\":2,\"deps\":[\"A\"]}\n";
        int bad = 0, blank = 0;
        Graph g; build_graph(g, evs_from_text(txt, bad, blank));
        check("cycle detected", g.cyclic);
        check("both nodes named in the cycle", g.cycle_nodes.size() == 2);
        Analysis a;
        check("analyse returns false", analyse(g, a, false) == false);
    }

    // ---- case 4 (adversarial): dep ends after the successor starts; dup id; unknown dep; bad line
    {
        ++cases;
        std::printf("case 4 (adversarial): timing violation, duplicate id, unknown dep, garbage line\n");
        const std::string txt =
            "{\"id\":\"A\",\"name\":\"a\",\"engine\":\"copy\",\"start\":0,\"end\":10,\"deps\":[]}\n"
            "{\"id\":\"B\",\"name\":\"b\",\"engine\":\"compute\",\"start\":5,\"end\":6,\"deps\":[\"A\"]}\n"
            "{\"id\":\"A\",\"name\":\"dup\",\"engine\":\"copy\",\"start\":0,\"end\":1,\"deps\":[]}\n"
            "{\"id\":\"C\",\"name\":\"c\",\"engine\":\"host\",\"start\":11,\"end\":12,\"deps\":[\"NOPE\"]}\n"
            "this is not json\n";
        int bad = 0, blank = 0;
        auto v = evs_from_text(txt, bad, blank);
        Graph g; build_graph(g, v);
        check("duplicate id counted", g.n_dup == 1);
        check("unknown dependency counted", g.n_unknown == 1);
        check("timing violation counted", g.n_violation == 1);
        check("garbage line counted, graph still builds", bad == 1 && g.ev.size() == 3);
        Analysis a; analyse(g, a, false);
        check("makespan still 12 ms", near(a.makespan, 12.0, 1e-9));
    }

    // ---- case 5: cutting one dependency does save, exactly
    {
        ++cases;
        std::printf("case 5: one removable dependency (10 ms chain, 3 ms side branch)\n");
        const std::string txt =
            "{\"id\":\"A\",\"name\":\"a\",\"engine\":\"copy\",\"start\":0,\"end\":10,\"deps\":[]}\n"
            "{\"id\":\"B\",\"name\":\"b\",\"engine\":\"compute\",\"start\":10,\"end\":20,\"deps\":[\"A\"]}\n"
            "{\"id\":\"Z\",\"name\":\"z\",\"engine\":\"host\",\"start\":0,\"end\":3,\"deps\":[]}\n";
        int bad = 0, blank = 0;
        Graph g; build_graph(g, evs_from_text(txt, bad, blank));
        Analysis a; analyse(g, a, false);
        check("makespan 20 ms", near(a.makespan, 20.0, 1e-9));
        check("cut A->B saves exactly 10 ms", near(a.best_saving, 10.0, 1e-9));
        check("the winning cut is A->B", !a.cuts.empty() && g.ev[a.cuts[0].from].id == "A" &&
                                        g.ev[a.cuts[0].to].id == "B");
    }

    // ---- case 6: zero-duration marker + determinism
    {
        ++cases;
        std::printf("case 6: zero-duration markers and byte-identical reruns\n");
        const std::string txt =
            "{\"id\":\"m0\",\"name\":\"plan_start\",\"engine\":\"host\",\"start\":0,\"end\":0,\"deps\":[]}\n"
            "{\"id\":\"m1\",\"name\":\"plan_end\",\"engine\":\"host\",\"start\":2,\"end\":2,\"deps\":[\"m0\"]}\n"
            "{\"id\":\"k\",\"name\":\"kernel\",\"engine\":\"gemm\",\"start\":2,\"end\":7,\"deps\":[\"m1\"]}\n"
            "{\"id\":\"o\",\"name\":\"store\",\"engine\":\"copy\",\"start\":7,\"end\":8,\"deps\":[\"k\"]}\n";
        int bad = 0, blank = 0;
        Graph g1; build_graph(g1, evs_from_text(txt, bad, blank));
        Analysis a1; analyse(g1, a1, false);
        Graph g2; build_graph(g2, evs_from_text(txt, bad, blank));
        Analysis a2; analyse(g2, a2, false);
        bool same = a1.chain.size() == a2.chain.size() && a1.cuts.size() == a2.cuts.size();
        for (size_t i = 0; same && i < a1.chain.size(); ++i) same = a1.chain[i] == a2.chain[i];
        check("makespan 8 ms, k->o on the chain", near(a1.makespan, 8.0, 1e-9) && a1.chain.size() == 2 &&
                                                 g1.ev[a1.chain[0]].id == "k" && g1.ev[a1.chain[1]].id == "o");
        check("the 2 ms idle before plan_end is reported", near(g1.idle[g1.idx["m1"]], 2.0, 1e-9));
        check("rerun gives the same chain", same);
    }

    // ---- case 7: the d232-shaped chunk (45 layers), arithmetic check at real scale
    {
        ++cases;
        std::printf("case 7: synthetic 45-layer chunk in the d232 shape (135 events + lead)\n");
        const int L = 45;
        const double lead = 300.0, win = 4406.0 / L, ring = 2118.0 / L, copy = 555.0 / L;
        const std::string txt = synth_chunk(L, win, ring, copy, lead);
        int bad = 0, blank = 0;
        auto v = evs_from_text(txt, bad, blank);
        Graph g; build_graph(g, v);
        Analysis a; analyse(g, a, false);
        const double expect = lead + L * (std::max(win, ring) + copy);
        check("every event parsed (136)", (int)g.ev.size() == 3 * L + 1);
        check("makespan equals the constructed wall", near(a.makespan, expect, 1e-6));
        check("dependency-bound equals measured (no idle)", near(a.model_makespan, a.makespan, 1e-6));
        check("chain runs through all 45 windows", a.chain.size() == 2 * L + 1);
        bool top_ok = !a.top3_name.empty() && a.top3_name[0].key == "mixer_window";
        check("top contributor is the mixer window chain", top_ok);
        check("ring waits carry slack (window is longer) -> off the chain",
              near(g.slack[g.idx["r00"]], win - ring, 1e-6));
        // the honest answer of the model: cutting ONE window->copy edge buys window - ring per
        // layer (the copy then starts when the ring wait is done, not when the window is done).
        // Cutting lead->w00 buys nothing: r00 still waits for lead, so c00 stays where it was.
        check("biggest single cut is 50.844 ms = window - ring",
              near(a.best_saving, win - ring, 1e-6));
        std::printf("    -> top cut: %s->%s %.3f ms\n", g.ev[a.cuts[0].from].id.c_str(),
                    g.ev[a.cuts[0].to].id.c_str(), a.cuts[0].saving);
        // and the winner is the lead edge - but it buys 50.844 ms, NOT the 300 ms of lead: the
        // copy lane (max(window, ring)) bounds it.  That is the sentence the counters cannot say.
        check("the winner is lead->w00", !a.cuts.empty() && g.ev[a.cuts[0].from].id == "lead" &&
              g.ev[a.cuts[0].to].id == "w00");
        std::printf("    -> makespan %.3f ms, window %.3f ms, copy %.3f ms, ring %.3f ms per layer\n",
                    a.makespan, win, copy, ring);
    }

    // ---- case 8: the ring wait is the longer of the two -> it IS on the chain, and the tool says
    //          what a cut of that dependency would buy (the question the counters cannot answer)
    {
        ++cases;
        std::printf("case 8: same chunk shape, ring wait 100 ms/layer against a 40 ms window\n");
        const int L = 45;
        const double lead = 0.0, win = 40.0, ring = 100.0, copy = 10.0;
        const std::string txt = synth_chunk(L, win, ring, copy, lead);
        int bad = 0, blank = 0;
        Graph g; build_graph(g, evs_from_text(txt, bad, blank));
        Analysis a; analyse(g, a, false);
        const double expect = lead + L * (ring + copy);
        check("makespan is ring+copy per layer", near(a.makespan, expect, 1e-6));
        // lead has zero duration here, so it is not a link of the weighted chain: 45 rings + 45 copies
        check("chain runs through all 45 ring waits", a.chain.size() == 2 * L &&
              g.ev[a.chain.front()].id == "r00" && g.ev[a.chain.back()].id == "c44");
        check("top contributor is the ring wait",
              !a.top3_name.empty() && a.top3_name[0].key == "ring_wait");
        check("cutting one ring->copy edge saves ring-win = 60 ms", near(a.best_saving, ring - win, 1e-6));
    }

    std::printf("\n%d cases, %d failed\n", cases, fails);
    if (fails == 0) { std::printf("SELFTEST ok\n"); return 0; }
    std::printf("SELFTEST FAILED\n");
    return 1;
}

// ---------------------------------------------------------------- main

int main(int argc, char** argv) {
    const char* path = nullptr;
    bool json = false, all_edges = false, serial = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--selftest")) return selftest();
        else if (!std::strcmp(argv[i], "--json")) json = true;
        else if (!std::strcmp(argv[i], "--time")) g_timing = true;
        else if (!std::strcmp(argv[i], "--all-edges")) all_edges = true;
        else if (!std::strcmp(argv[i], "--no-serial")) serial = false;
        else if (!std::strcmp(argv[i], "--emit") && i + 1 < argc) {
            const int L = std::atoi(argv[++i]);
            const double per = 4406.0 / 45.0, per_ring = 2118.0 / 45.0, per_copy = 555.0 / 45.0;
            const std::string t = synth_chunk(L > 0 ? L : 45, per, per_ring, per_copy, 300.0);
            std::fwrite(t.data(), 1, t.size(), stdout);
            return 0;
        }
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::printf("usage: a024 [--json] [--all-edges] [--no-serial] <timeline.jsonl> | --selftest | --emit N\n");
            return 0;
        } else path = argv[i];
    }
    if (!path) { std::printf("usage: a024 [--json] [--all-edges] [--no-serial] <timeline.jsonl> | --selftest | --emit N\n"); return 2; }

    std::vector<Event> in;
    Graph g;
    tick();
    if (!read_events(path, in, g)) return 2;
    tock(0);
    tick();
    build_graph(g, in, serial);
    tock(1);
    if (g.cyclic) {
        std::printf("CYCLE: dependency cycle, %d nodes not orderable:", (int)g.cycle_nodes.size());
        for (size_t k = 0; k < g.cycle_nodes.size() && k < 8; ++k)
            std::printf(" %s", g.ev[g.cycle_nodes[k]].id.c_str());
        std::printf("\n");
        return 2;
    }
    Analysis a;
    if (!analyse(g, a, all_edges)) return 2;
    if (json) print_json(g, a, path);
    else print_report(g, a, path);
    if (g_timing) {
        const char* nm[6] = {"parse", "build", "cpm/slack", "chain", "groups", "sweep"};
        double tot = 0;
        for (int i = 0; i < 6; ++i) tot += g_phase_us[i];
        std::fprintf(stderr, "time: ");
        for (int i = 0; i < 6; ++i) std::fprintf(stderr, "%s %.1f us  ", nm[i], g_phase_us[i]);
        std::fprintf(stderr, "| total %.1f us\n", tot);
    }
    return 0;
}
