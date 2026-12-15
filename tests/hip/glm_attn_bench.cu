// Decode-only, model-free benchmark of the GLM decode attention's two largest kernels at Maya-M's geometry (090 C10:
// at the near-full 128K point the indexer's scores and MLA's split attention are its largest attention stages): the
// original kernels against the take-two shapes (glm_fast.cu dsa_score2 / mla_split2 + mla_combine2), every shape
// checked bit for bit - the scores, the selected cells and the attention's context - before it is timed.
// Run from the build directory:
//   glm_attn_bench                 parity of the default shapes, then their timings
//   glm_attn_bench --parity-only   parity only (a ctest)
//   glm_attn_bench --sweep         every take-two shape
// Geometry (docs/GLM5-FLASH.md): the indexer's 32 heads x 128, pools of 4 positions, the top 512 pools (index_topk
// 2048) and the 3-position tail; MLA's 64 heads, kv_lora 512, qk_nope 256, FP16 latents (the engine's default cache).
// The points are the 090 fixtures' native prompt counts: 28,517 (32K), 114,093 (114K), 130,397 (nf128k).
// Timing scope: in the engine a layer's pooled keys and selected latent rows come from VRAM (a whole token's weights
// pass between two calls of a layer), its query, weights and partials straight from the kernels before.  So every
// timed call reads pooled keys / latent rows last read >= 256 MiB of such reads earlier - past the RX 7900's 96 MB
// Infinity Cache: the indexer rotates over >= 256 MiB of distinct pooled copies; MLA over 128 DISJOINT cell sets (one
// shuffled permutation of a 512 MiB latent pool's rows, cut into sets: no row in two sets), each round all of them, the
// rotation never restarting (warm-up and rounds continue it); the query, the head weights and the partials stay hot
// as in the engine.  The copies and sets are bounded (<= 128, <= 512 MiB); the bench prints the bytes each round reads.
#include "maya/kernels/glm_expert_bench.hpp"
#include "maya/kernels/glm_fast.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

namespace gf = maya::kernels::glmf;
namespace hb = maya::kernels::glmf::hip_expert_bench;
namespace {
constexpr int kH = 32, kK = 128, kPool = 4, kTop = 512, kTail = kPool - 1;
constexpr int kHeads = 64, kLora = 512, kNope = 256, kSel = kTop * kPool + kTail;
constexpr int kRows = 32768, kRowsCold = 524288;   // parity's latent rows; timing's (512 MB of FP16 rows)
constexpr int kPoints[] = {28517, 114093, 130397};

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}
template<class T> T* dev_copy(const std::vector<T>& h) {
    T* d = nullptr;
    check(hipMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)), "hipMalloc");
    if (!h.empty()) check(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    return d;
}
template<class T> std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> h(n);
    check(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "D2H");
    return h;
}
// differing words (bitwise) and the reference's / the shape's non-finite values
struct Diff {
    size_t differ = 0, nonfinite = 0;
    double max_abs = 0.0, rms = 0.0, rms_ref = 0.0;
};
Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    double sq = 0.0, sqr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d.differ += std::memcmp(&a[i], &b[i], 4) != 0;
        d.nonfinite += !std::isfinite(a[i]) || !std::isfinite(b[i]);
        const double t = (double) a[i] - (double) b[i];
        d.max_abs = std::fmax(d.max_abs, std::fabs(t));
        sq += t * t;
        sqr += (double) a[i] * (double) a[i];
    }
    if (!a.empty()) {
        d.rms = std::sqrt(sq / (double) a.size());
        d.rms_ref = std::sqrt(sqr / (double) a.size());
    }
    return d;
}
// A055: dump a context to <file> (raw f32) so two processes can be compared offline
void dump_ctx(const char* file, const std::vector<float>& v) {
    if (std::FILE* f = std::fopen(file, "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
    }
}

// the median of 7 rounds of `calls` launches; launch(seq) gets one running sequence number over the warm-up and every
// round (a rotation by seq % n never restarts, so a round of n calls reads all n copies)
double time_us(hipStream_t s, int calls, const std::function<void(int)>& launch) {
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event");
    check(hipEventCreate(&b), "event");
    int seq = 0;
    for (int i = 0; i < calls; ++i) launch(seq++);
    check(hipStreamSynchronize(s), "warmup");
    std::vector<double> v;
    for (int rnd = 0; rnd < 7; ++rnd) {
        check(hipEventRecord(a, s), "record");
        for (int i = 0; i < calls; ++i) launch(seq++);
        check(hipEventRecord(b, s), "record");
        check(hipEventSynchronize(b), "sync");
        float ms = 0;
        check(hipEventElapsedTime(&ms, a, b), "elapsed");
        v.push_back(ms * 1000.0 / calls);
    }
    std::sort(v.begin(), v.end());
    check(hipEventDestroy(a), "event");
    check(hipEventDestroy(b), "event");
    return v[v.size() / 2];
}

// A752 (A736/A769): a compute-bound form needs >= 2000 us idle between two launches, else the card clocks down to
// ~54 % under the 150 W cap and the numbers come out 1.2-1.6x too slow.  With gap_us > 0 every single call is
// bracketed by its own events, so the idle itself is not timed; the wall time per call (gap + kernel) is reported
// alongside and must be >= gap_us.  gap_us == 0 is the old Dauerlast path and is a diagnosis, not a report.
struct Timing {
    double first = 0.0, min = 0.0, med = 0.0, max = 0.0, wall = 0.0;
    int n = 0, gap = 0;
};
Timing time_gap(hipStream_t s, int calls, int gap_us, const std::function<void(int)>& launch) {
    Timing T;
    T.gap = gap_us > 0 ? gap_us : 0;
    if (T.gap == 0) {
        T.med = time_us(s, calls, launch);
        T.n = calls;
        T.first = T.min = T.max = T.med;
        T.wall = T.med;
        return T;
    }
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event");
    check(hipEventCreate(&b), "event");
    int seq = 0;
    for (int i = 0; i < calls; ++i) launch(seq++);
    check(hipStreamSynchronize(s), "warmup");
    std::vector<double> v, w;
    for (int rnd = 0; rnd < 7; ++rnd) {
        for (int i = 0; i < calls; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            usleep((useconds_t) T.gap);
            check(hipEventRecord(a, s), "record");
            launch(seq++);
            check(hipEventRecord(b, s), "record");
            check(hipEventSynchronize(b), "sync");
            float ms = 0;
            check(hipEventElapsedTime(&ms, a, b), "elapsed");
            const auto t1 = std::chrono::steady_clock::now();
            v.push_back(ms * 1000.0);
            w.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    // per round the first call is the one right after the round boundary; nothing special - every call keeps its gap
    Timing S = T;
    S.n = (int) v.size();
    S.first = v.front();
    std::vector<double> vs = v, ws = w;
    std::sort(vs.begin(), vs.end());
    std::sort(ws.begin(), ws.end());
    S.min = vs.front();
    S.med = vs[vs.size() / 2];
    S.max = vs.back();
    S.wall = ws[ws.size() / 2];
    check(hipEventDestroy(a), "event");
    check(hipEventDestroy(b), "event");
    return S;
}

std::vector<std::string> dsa_shapes(bool sweep) {
    if (!sweep) return {"rl2b4", "rl1b4", "sl2b4", "sx2b4"};
    std::vector<std::string> v;
    for (char q : {'r', 's'})
        for (char l : {'l', 'x'})
            for (char p : {'1', '2'})
                for (int b : {2, 4, 8, 16}) v.push_back(std::string(1, q) + l + p + "b" + std::to_string(b));
    return v;
}
std::vector<std::string> mla_shapes(bool sweep) {
    if (!sweep) return {"h64lvc", "h32lvc", "h16lvc", "h16xeo"};
    std::vector<std::string> v;
    for (const char* h : {"16", "32", "64"})
        for (char l : {'l', 'x'})
            for (char st : {'v', 'e'})
                for (char c : {'c', 'o'}) v.push_back(std::string("h") + h + l + st + c);
    return v;
}

// the butterflies: every lane's sum and max, across the lanes against the shuffles, over 4096 warps of mixed values
// (normal, wide exponents, signed zeros, subnormals)
bool reduce_parity(hipStream_t s) {
    const int warps = 4096, n = warps * 32;
    std::mt19937 rng(0x7ed5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-60, 60), kind(0, 15);
    std::vector<float> in(n);
    for (float& f : in) {
        const int k = kind(rng);
        f = k == 0 ? 0.0f : k == 1 ? -0.0f : k == 2 ? std::ldexp(nd(rng), -140) : std::ldexp(nd(rng), k < 8 ? 0 : ex(rng));
    }
    float* d_in = dev_copy(in);
    float *a, *b, *c, *d;
    check(hipMalloc(&a, n * 4), "hipMalloc");
    check(hipMalloc(&b, n * 4), "hipMalloc");
    check(hipMalloc(&c, n * 4), "hipMalloc");
    check(hipMalloc(&d, n * 4), "hipMalloc");
    hb::warp_reduce_check(d_in, a, b, c, d, warps, s);
    check(hipStreamSynchronize(s), "reduce");
    const auto sa = host_copy(a, n), sb = host_copy(b, n), ma = host_copy(c, n), mb = host_copy(d, n);
    const Diff ds = compare(sa, sb), dm = compare(ma, mb);
    // (finite inputs: a non-finite sum or max fails the row even where both butterflies agree on it)
    const bool ok = ds.differ == 0 && dm.differ == 0 && ds.nonfinite == 0 && dm.nonfinite == 0;
    std::printf("parity reduce warps=%d outputs=%d sum_differ=%zu max_differ=%zu nonfinite=%zu %s\n", warps, n, ds.differ,
                dm.differ, ds.nonfinite + dm.nonfinite, ok ? "PASS" : "FAIL");
    for (float* p : {d_in, a, b, c, d}) check(hipFree(p), "free");
    return ok;
}

// ---- the indexer's scores: one point's inputs, the original's scores and cells as the reference
struct DsaPoint {
    int ctx, n_vis, top, n_sel;
    std::vector<float*> pooled;   // copies (timing cycles them; parity reads copy 0)
    float *iq, *iw, *score, *ref;
    int *cells, *ref_cells;
};
DsaPoint dsa_point(int ctx, int n_pools_override, uint32_t seed, int copies) {
    DsaPoint P;
    P.ctx = ctx;
    P.n_vis = n_pools_override > 0 ? n_pools_override : (ctx + 1) / kPool;
    P.top = std::min(kTop, P.n_vis);
    P.n_sel = kPool * P.top + kTail;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f), wd(0.f, 0.1f);
    std::vector<float> iq(kH * kK), iw(kH), pk((size_t) P.n_vis * kK);
    for (float& f : iq) f = nd(rng);
    for (float& f : iw) f = wd(rng);
    for (int c = 0; c < copies; ++c) {
        for (float& f : pk) f = nd(rng);
        if (c == 0 && P.n_vis > 64)   // exact ties: pools 1..8 copy pool 0 (the tie rule: the lower index first)
            for (int t = 1; t <= 8; ++t) std::copy(pk.begin(), pk.begin() + kK, pk.begin() + (size_t) t * kK);
        P.pooled.push_back(dev_copy(pk));
    }
    P.iq = dev_copy(iq);
    P.iw = dev_copy(iw);
    check(hipMalloc(&P.score, (size_t) P.n_vis * 4), "hipMalloc");
    check(hipMalloc(&P.ref, (size_t) P.n_vis * 4), "hipMalloc");
    check(hipMalloc(&P.cells, (size_t) P.n_sel * 4), "hipMalloc");
    check(hipMalloc(&P.ref_cells, (size_t) P.n_sel * 4), "hipMalloc");
    return P;
}
void dsa_free(DsaPoint& P) {
    for (float* p : P.pooled) check(hipFree(p), "free");
    for (void* p : {(void*) P.iq, (void*) P.iw, (void*) P.score, (void*) P.ref, (void*) P.cells, (void*) P.ref_cells})
        check(hipFree(p), "free");
}
void dsa_run(const DsaPoint& P, int copy, float* score, int* cells, hipStream_t s) {
    gf::dsa_score(P.iq, P.pooled[copy], P.iw, kK, kH, P.n_vis, score, s);
    if (cells) gf::dsa_select(score, P.n_vis, kPool, P.top, P.n_sel, P.ctx, cells, s);
}
bool dsa_parity(DsaPoint& P, const std::vector<std::string>& shapes, uint32_t seed, std::vector<bool>& exact, hipStream_t s) {
    hb::dsa_score_config("original");
    dsa_run(P, 0, P.ref, P.ref_cells, s);
    check(hipStreamSynchronize(s), "ref");
    const auto ref = host_copy(P.ref, P.n_vis);
    const auto ref_cells = host_copy(P.ref_cells, P.n_sel);
    bool ok = true;
    for (size_t k = 0; k < shapes.size(); ++k) {
        const std::string& sh = shapes[k];
        if (!hb::dsa_score_config(sh.c_str())) { std::fprintf(stderr, "no shape %s\n", sh.c_str()); return false; }
        check(hipMemset(P.score, 0xff, (size_t) P.n_vis * 4), "memset");
        check(hipMemset(P.cells, 0x7f, (size_t) P.n_sel * 4), "memset");
        dsa_run(P, 0, P.score, P.cells, s);
        check(hipStreamSynchronize(s), "shape");
        const Diff d = compare(ref, host_copy(P.score, P.n_vis));
        const auto cells = host_copy(P.cells, P.n_sel);
        size_t cd = 0;
        for (int i = 0; i < P.n_sel; ++i) cd += cells[i] != ref_cells[i];
        const bool pass = d.differ == 0 && d.nonfinite == 0 && cd == 0;
        ok &= pass;
        exact[k] = exact[k] && pass;
        std::printf("parity dsa_score ctx=%d n_vis=%d seed=%u %-7s outputs=%d differ=%zu nonfinite=%zu cells=%d cells_differ=%zu %s\n",
                    P.ctx, P.n_vis, seed, sh.c_str(), P.n_vis, d.differ, d.nonfinite, P.n_sel, cd, pass ? "PASS" : "FAIL");
    }
    hb::dsa_score_config(nullptr);
    return ok;
}
void dsa_timing(DsaPoint& P, const std::vector<std::string>& shapes, const std::vector<bool>& exact, hipStream_t s,
                int gap_us) {
    const int copies = (int) P.pooled.size();
    const char* reg = gap_us > 0 ? "erholt" : "dauerlast";
    hb::dsa_score_config("original");
    const double t_ref = time_us(s, copies, [&](int i) { dsa_run(P, i % copies, P.ref, nullptr, s); });
    const double bytes = (double) P.n_vis * kK * 4;
    for (size_t k = 0; k < shapes.size(); ++k) {
        hb::dsa_score_config(shapes[k].c_str());
        const double t = time_us(s, copies, [&](int i) { dsa_run(P, i % copies, P.score, nullptr, s); });
        std::printf("bench dsa_score ctx=%d n_vis=%d %-7s %8.1f us %6.1f GB/s | original %8.1f us %6.1f GB/s | %.3fx %s\n",
                    P.ctx, P.n_vis, shapes[k].c_str(), t, bytes / t / 1000.0, t_ref, bytes / t_ref / 1000.0, t_ref / t,
                    exact[k] ? "bit-exact" : "DIFFERS");
    }
    hb::dsa_score_config("original");
    const Timing T0 = time_gap(s, copies, gap_us, [&](int i) {
        (void) i;
        gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.ref_cells, s);
    });
    const double t_sel = T0.med;
    std::printf("FORM name=dsa_select_original gap_us=%d regime=%s n=%d n_vis=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                "us_max=%.1f wall_us=%.1f\n", T0.gap, reg, T0.n, P.n_vis, T0.first, T0.min, T0.med, T0.max, T0.wall);
    // A718: the split radix select against the reference - the same cells, then the time
    {
        const auto ref_cells = host_copy(P.ref_cells, P.n_sel);
        for (int mode : {1, 4, 12, 20, 21}) {   // 1 A753 coalesced + unrolled rank (control), 4 A718, 10 bitonic, 20/21 A787 one-launch
            hb::dsa_select_config(mode);
            check(hipMemset(P.cells, 0x7f, (size_t) P.n_sel * 4), "memset");
            gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.cells, s);
            check(hipStreamSynchronize(s), "split select");
            const auto cells = host_copy(P.cells, P.n_sel);
            size_t cd = 0, uns = 0;
            for (int i = 0; i < P.n_sel; ++i) cd += cells[i] != ref_cells[i], uns += cells[i] == -1;
            std::printf("DUMP m%d cells[0..7]=", mode);
            for (int i = 0; i < 8; ++i) std::printf(" %d", cells[i]);
            std::printf(" | ref=");
            for (int i = 0; i < 8; ++i) std::printf(" %d", ref_cells[i]);
            std::printf(" | unset=%zu\n", uns);
            const Timing T1 = time_gap(s, copies, gap_us, [&](int) {
                gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.cells, s);
            });
            std::printf("FORM name=dsa_select_m%d gap_us=%d regime=%s n=%d n_vis=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                        "us_max=%.1f wall_us=%.1f cells=%d cells_differ=%zu %.3fx %s\n", mode, T1.gap, reg, T1.n,
                        P.n_vis, T1.first, T1.min, T1.med, T1.max, T1.wall, P.n_sel, cd, t_sel / T1.med,
                        cd == 0 ? "bit-exact" : "DIFFERS");
        }
        {   // A753 diagnosis: the coalesced final block's winner table at the 131K point
            hb::dsa_select_config(5);
            hb::dsa_sel_prof(1);
            for (int i = 0; i < 2; ++i) gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.cells, s);
            check(hipStreamSynchronize(s), "wdump");
            unsigned long long ph[8] = {0}, wd[512] = {0};
            const bool g1 = hb::dsa_sel_prof_read(ph), g2 = hb::dsa_sel_wdump(wd, 512);
            hb::dsa_sel_prof(0);
            const auto cc = host_copy(P.cells, P.n_sel);
            size_t uns = 0, wrong = 0;
            for (int i = 0; i < P.n_sel; ++i) uns += cc[i] == -1, wrong += cc[i] != ref_cells[i];
            std::printf("WDUMP n_vis=%d cut=0x%08llx need_eq=%llu n_gt=%llu nt=%llu cb=%llu got=%d/%d unset=%zu wrong=%zu\n",
                        P.n_vis, ph[0], ph[1], ph[2], ph[3], ph[4], g1, g2, uns, wrong);
            for (int i = 0; i < 6; ++i)
                std::printf("WDUMP   [%3d] %016llx  (%d)\n", i, wd[i], (int) ~(unsigned) (wd[i] & 0xffffffffull));
            {   // is the table the reference's set? distinct count, and how the ranks come out
                std::vector<unsigned long long> v(wd, wd + 512);
                std::sort(v.begin(), v.end());
                size_t dup = 0;
                for (size_t i = 1; i < v.size(); ++i) dup += v[i] == v[i - 1];
                size_t bad_key = 0, bad_ref = 0;
                for (int i = 0; i < 512; ++i) bad_key += (unsigned) (wd[i] >> 32) < ph[0];
                std::printf("WDUMP   table: dup=%zu key_below_cut=%zu distinct=%zu\n", dup, bad_key, v.size() - dup);
            int wx[96] = {0};
            if (hb::dsa_sel_waux(wx)) {
                std::printf("WDUMP   sums gt=");
                int s0 = 0;
                for (int w = 0; w < 16; ++w) s0 += wx[w];
                std::printf("%d  og_last+gt_last=%d\n", s0, wx[16 + 15] + wx[15]);
                for (int w = 0; w < 16; ++w)
                    std::printf("WDUMP   w%02d gt=%4d og=%4d gather_ran=%4d (end-og=%d)\n", w, wx[w], wx[16 + w],
                                wx[32 + w], wx[32 + w] - wx[16 + w]);
                std::printf("PHASE2 coalesced: count=%d scan=%d gather=%d rank+cells=%d cycles\n", wx[64], wx[65], wx[66],
                        wx[67]);
            std::printf("WDUMP   ballot tile0 wave0: lane0 lo=0x%08x hi=0x%08x | lane40 lo=0x%08x hi=0x%08x\n", wx[48],
                            wx[49], wx[50], wx[51]);
            }
            }
        }
        for (int mode : {2, 3, 13}) {   // the halves alone (radix passes / final block), for the cost accounting
            hb::dsa_select_config(mode);
            const Timing T2 = time_gap(s, copies, gap_us, [&](int) {
                gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.cells, s);
            });
            std::printf("FORM name=dsa_select_m%d_half gap_us=%d regime=%s n=%d n_vis=%d us_first=%.1f us_min=%.1f "
                        "us_med=%.1f us_max=%.1f wall_us=%.1f\n", mode, T2.gap, reg, T2.n, P.n_vis, T2.first, T2.min,
                        T2.med, T2.max, T2.wall);
            if (mode == 3) {   // A753: the A718 final block's phases, as shares of the measured call
                hb::dsa_select_config(3);
                hb::dsa_sel_prof(1);
                for (int i = 0; i < 4; ++i) gf::dsa_select(P.ref, P.n_vis, kPool, P.top, P.n_sel, P.ctx, P.cells, s);
                check(hipStreamSynchronize(s), "prof");
                unsigned long long ph[8] = {0};
                const bool got = hb::dsa_sel_prof_read(ph);
                hb::dsa_sel_prof(0);
                unsigned long long tot = 0;
                for (int i = 1; i < 7; ++i) tot += ph[i];
                if (got && tot > 0) {
                    const char* nm[7] = {"(abs)", "zero", "count", "scan", "gather", "rank", "tail"};
                    std::printf("PHASE sel_final n_vis=%d cycles_total=%llu call_us=%.1f\n", P.n_vis, tot, T2.med);
                    for (int i = 1; i < 7; ++i)
                        std::printf("PHASE   %-7s %10llu cyc %6.1f %% %8.1f us\n", nm[i], ph[i],
                                    100.0 * (double) ph[i] / (double) tot, T2.med * (double) ph[i] / (double) tot);
                }
            }
        }
        hb::dsa_select_config(0);
    }
    hb::dsa_score_config(nullptr);
}

// ---- MLA's split attention: q_abs, FP16 latent rows and the selected cells (a pattern of masked ones)
struct MlaInputs {
    float *q_abs, *ctx, *ref;
    uint16_t* lat;
    std::vector<int*> cells;   // disjoint sets (timing cycles them; parity reads set 0)
    size_t touched;            // the latent bytes one pass over every set reads (masked cells read nothing)
    bool q8 = false;           // A055: INT8 records (544 B a row) instead of FP16 rows - the engine's --kv int8
};
uint16_t half_bits(float f) { return std::bit_cast<uint16_t>(__float2half(f)); }
// pattern: "all" every cell a row; "tail" the select's last 3 positions masked (-1, a context that ends mid-pool);
// "chunk" also a whole 32-cell chunk masked (its max -inf, its weights 0, the merge skipping it)
// set k of a pool's rows: the k-th kSel rows of one shuffled permutation (the sets are disjoint)
std::vector<int> cell_set(const std::vector<int>& perm, int k, const char* pattern) {
    std::vector<int> c(perm.begin() + (size_t) k * kSel, perm.begin() + (size_t) (k + 1) * kSel);
    if (std::strcmp(pattern, "all") != 0)
        for (int m = 0; m < kTail; ++m) c[kSel - 1 - m] = -1;
    if (std::strcmp(pattern, "chunk") == 0)
        for (int i = 32 * 5; i < 32 * 6; ++i) c[i] = -1;
    return c;
}
MlaInputs mla_inputs(const char* pattern, int sets, uint32_t seed, int n_rows) {
    MlaInputs M;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) kHeads * kLora);
    for (float& f : q) f = nd(rng);
    std::vector<uint16_t> lat;
    M.q8 = std::getenv("MAYA_ATTN_Q8") != nullptr;
    if (M.q8) {                                   // one record a row: 512 int8, then 16 FP16 steps (32 B)
        const int rec = kLora + 2 * (kLora / 32);
        std::vector<uint8_t> r((size_t) n_rows * rec, 0);
        for (int row = 0; row < n_rows; ++row) {
            std::vector<float> y((size_t) kLora);
            for (float& f : y) f = __half2float(std::bit_cast<__half>(half_bits(nd(rng))));
            for (int g = 0; g < kLora / 32; ++g) {
                float amax = 0.0f;
                for (int c = 32 * g; c < 32 * g + 32; ++c) amax = std::fmax(amax, std::fabs(y[(size_t) c]));
                const uint16_t d16 = half_bits(amax / 127.0f);
                const float d = __half2float(std::bit_cast<__half>(d16));
                std::memcpy(&r[(size_t) row * rec + kLora + 2 * g], &d16, 2);
                for (int c = 32 * g; c < 32 * g + 32; ++c) {
                    const int qv = d > 0.0f ? std::max(-127, std::min(127, (int) std::lrint(y[(size_t) c] / d))) : 0;
                    r[(size_t) row * rec + c] = (uint8_t) (int8_t) qv;
                }
            }
        }
        lat.resize(((size_t) n_rows * rec) / 2);
        std::memcpy(lat.data(), r.data(), r.size());
    } else {
        lat.resize((size_t) n_rows * kLora);
        for (uint16_t& h : lat) h = half_bits(nd(rng));
    }
    M.q_abs = dev_copy(q);
    M.lat = dev_copy(lat);
    if ((size_t) sets * kSel > (size_t) n_rows) {
        std::fprintf(stderr, "%d disjoint sets of %d rows need more than %d rows\n", sets, kSel, n_rows);
        std::exit(2);
    }
    std::vector<int> perm(n_rows);
    for (int i = 0; i < n_rows; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    M.touched = 0;
    for (int k = 0; k < sets; ++k) {
        const std::vector<int> c = cell_set(perm, k, pattern);
        for (int x : c) M.touched += x >= 0 ? (size_t) kLora * sizeof(uint16_t) : 0;
        M.cells.push_back(dev_copy(c));
    }
    check(hipMalloc(&M.ctx, (size_t) kHeads * kLora * 4), "hipMalloc");
    check(hipMalloc(&M.ref, (size_t) kHeads * kLora * 4), "hipMalloc");
    return M;
}
void mla_free(MlaInputs& M) {
    for (int* p : M.cells) check(hipFree(p), "free");
    for (void* p : {(void*) M.q_abs, (void*) M.ctx, (void*) M.ref, (void*) M.lat}) check(hipFree(p), "free");
}
// A752: the take-two merge alone (mla_combine2_kernel) on the live split; set by mla_parity, read by mla_timing
bool g_cmb2_ok = false;

bool mla_run(const MlaInputs& M, int set, float* ctx, hipStream_t s) {
    return gf::mla_attend(M.q_abs, M.lat, M.cells[set], kSel, kHeads, kNope, kLora, ctx, s, M.q8);
}
bool mla_parity_comb2(MlaInputs& M, const std::vector<float>& ref, hipStream_t s);

// A752: the live split kernel's head pack, one parameter at a time (8/32/64 heads a block against the 16 it runs)
int g_vhpb_exact[65] = {};
bool mla_parity_vhpb(MlaInputs& M, const std::vector<float>& ref, hipStream_t s) {
    bool ok = true;
    for (int hpb : {8, 32, 64}) {
        hb::mla_attn_config("original");
        hb::mla_vopt_hpb_config(hpb);
        check(hipMemset(M.ctx, 0xff, (size_t) kHeads * kLora * 4), "memset");
        mla_run(M, 0, M.ctx, s);
        check(hipStreamSynchronize(s), "vhpb");
        const auto got = host_copy(M.ctx, (size_t) kHeads * kLora);
        const Diff d = compare(ref, got);
        const bool pass = d.differ == 0 && d.nonfinite == 0;
        g_vhpb_exact[hpb] = pass ? 1 : 0;
        ok &= pass;
        std::printf("parity mla_vopt_hpb=%-2d q8=%d outputs=%d differ=%zu nonfinite=%zu max_abs=%.3e %s\n", hpb,
                    (int) M.q8, kHeads * kLora, d.differ, d.nonfinite, d.max_abs, pass ? "PASS" : "FAIL");
    }
    hb::mla_vopt_hpb_config(16);
    return ok;
}
bool mla_parity(MlaInputs& M, const char* pattern, const std::vector<std::string>& shapes, std::vector<bool>& exact, hipStream_t s) {
    hb::mla_attn_config("original");
    if (!mla_run(M, 0, M.ref, s)) { std::fprintf(stderr, "mla_attend not available\n"); return false; }
    check(hipStreamSynchronize(s), "ref");
    const auto ref = host_copy(M.ref, (size_t) kHeads * kLora);
    bool ok = true;
    for (size_t k = 0; k < shapes.size(); ++k) {
        const std::string& sh = shapes[k];
        if (!hb::mla_attn_config(sh.c_str())) { std::fprintf(stderr, "no shape %s\n", sh.c_str()); return false; }
        check(hipMemset(M.ctx, 0xff, (size_t) kHeads * kLora * 4), "memset");
        mla_run(M, 0, M.ctx, s);
        check(hipStreamSynchronize(s), "shape");
        const auto got = host_copy(M.ctx, (size_t) kHeads * kLora);
        const Diff d = compare(ref, got);
        const bool pass = d.differ == 0 && d.nonfinite == 0;
        ok &= pass;
        exact[k] = exact[k] && pass;
        std::printf("parity mla_attend n_sel=%d cells=%-5s %-7s q8=%d outputs=%d differ=%zu nonfinite=%zu "
                    "max_abs=%.3e rms=%.3e rms_ref=%.3e %s\n", kSel, pattern, sh.c_str(), (int) M.q8, kHeads * kLora,
                    d.differ, d.nonfinite, d.max_abs, d.rms, d.rms_ref, pass ? "PASS" : "FAIL");
        if (const char* dd = std::getenv("MAYA_ATTN_DUMP")) {
            dump_ctx((std::string(dd) + "-ref.bin").c_str(), ref);
            dump_ctx((std::string(dd) + "-" + sh + (M.q8 ? "-q8" : "") + ".bin").c_str(), got);
        }
    }
    ok &= mla_parity_comb2(M, ref, s);
    ok &= mla_parity_vhpb(M, ref, s);
    hb::mla_attn_config(nullptr);
    return ok;
}

bool mla_parity_comb2(MlaInputs& M, const std::vector<float>& ref, hipStream_t s) {
    hb::mla_attn_config("original");
    hb::mla_comb2_config(1);
    check(hipMemset(M.ctx, 0xff, (size_t) kHeads * kLora * 4), "memset");
    mla_run(M, 0, M.ctx, s);
    check(hipStreamSynchronize(s), "comb2");
    const auto got = host_copy(M.ctx, (size_t) kHeads * kLora);
    const Diff d = compare(ref, got);
    const bool pass = d.differ == 0 && d.nonfinite == 0;
    hb::mla_comb2_config(0);
    g_cmb2_ok = pass;
    std::printf("parity mla_comb2 n_sel=%d q8=%d outputs=%d differ=%zu nonfinite=%zu max_abs=%.3e %s\n", kSel,
                (int) M.q8, kHeads * kLora, d.differ, d.nonfinite, d.max_abs, pass ? "PASS" : "FAIL");
    return pass;
}
void mla_timing(MlaInputs& M, const std::vector<std::string>& shapes, const std::vector<bool>& exact, int gap_us,
                hipStream_t s) {
    const int sets = (int) M.cells.size();
    const double bytes = (double) M.touched / (double) sets;   // the latent bytes one call reads (masked cells: none)
    const char* reg = gap_us > 0 ? "erholt" : "dauerlast";
    hb::mla_attn_config("original");
    const Timing t_ref = time_gap(s, sets, gap_us, [&](int i) { mla_run(M, i % sets, M.ref, s); });
    std::printf("bench mla_attend n_sel=%d original %8.1f us %6.1f GB/s | gap_us=%d\n", kSel, t_ref.med,
                bytes / t_ref.med / 1000.0, t_ref.gap);
    std::printf("FORM name=mla_original gap_us=%d regime=%s n=%d n_sel=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                "us_max=%.1f wall_us=%.1f gbs_med=%.1f exact=ref\n",
                t_ref.gap, reg, t_ref.n, kSel, t_ref.first, t_ref.min, t_ref.med, t_ref.max, t_ref.wall,
                bytes / t_ref.med / 1000.0);
    for (size_t k = 0; k < shapes.size(); ++k) {
        hb::mla_attn_config(shapes[k].c_str());
        const Timing t = time_gap(s, sets, gap_us, [&](int i) { mla_run(M, i % sets, M.ctx, s); });
        std::printf("bench mla_attend n_sel=%d %-7s %8.1f us | original %8.1f us | %.3fx %s | gap_us=%d\n", kSel,
                    shapes[k].c_str(), t.med, t_ref.med, t_ref.med / t.med, exact[k] ? "bit-exact" : "DIFFERS", t.gap);
        std::printf("FORM name=mla_%s gap_us=%d regime=%s n=%d n_sel=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                    "us_max=%.1f wall_us=%.1f gbs_med=%.1f speedup=%.3f exact=%s\n",
                    shapes[k].c_str(), t.gap, reg, t.n, kSel, t.first, t.min, t.med, t.max, t.wall,
                    bytes / t.med / 1000.0, t_ref.med / t.med, exact[k] ? "bit-exact" : "DIFFERS");
    }
    // A752: one parameter - the merge kernel - on the live split
    {
        hb::mla_attn_config("original");
        hb::mla_comb2_config(1);
        const Timing t = time_gap(s, sets, gap_us, [&](int i) { mla_run(M, i % sets, M.ctx, s); });
        hb::mla_comb2_config(0);
        std::printf("bench mla_attn_comb2 n_sel=%d %8.1f us | original %8.1f us | %.3fx %s | gap_us=%d\n", kSel, t.med,
                    t_ref.med, t_ref.med / t.med, g_cmb2_ok ? "bit-exact" : "DIFFERS", t.gap);
        std::printf("FORM name=mla_comb2 gap_us=%d regime=%s n=%d n_sel=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                    "us_max=%.1f wall_us=%.1f gbs_med=%.1f speedup=%.3f exact=%s\n",
                    t.gap, reg, t.n, kSel, t.first, t.min, t.med, t.max, t.wall, bytes / t.med / 1000.0,
                    t_ref.med / t.med, g_cmb2_ok ? "bit-exact" : "DIFFERS");
    }
    // A752: one parameter - the head pack of the live split kernel (the merge stays the reference's)
    for (int hpb : {8, 32, 64}) {
        hb::mla_attn_config("original");
        hb::mla_vopt_hpb_config(hpb);
        const Timing t = time_gap(s, sets, gap_us, [&](int i) { mla_run(M, i % sets, M.ctx, s); });
        hb::mla_vopt_hpb_config(16);
        std::printf("bench mla_attn_hpb%-2d n_sel=%d %8.1f us | original %8.1f us | %.3fx %s | gap_us=%d\n", hpb, kSel,
                    t.med, t_ref.med, t_ref.med / t.med, g_vhpb_exact[hpb] ? "bit-exact" : "DIFFERS", t.gap);
        std::printf("FORM name=mla_hpb%d gap_us=%d regime=%s n=%d n_sel=%d us_first=%.1f us_min=%.1f us_med=%.1f "
                    "us_max=%.1f wall_us=%.1f gbs_med=%.1f speedup=%.3f exact=%s\n",
                    hpb, t.gap, reg, t.n, kSel, t.first, t.min, t.med, t.max, t.wall, bytes / t.med / 1000.0,
                    t_ref.med / t.med, g_vhpb_exact[hpb] ? "bit-exact" : "DIFFERS");
    }
    hb::mla_attn_config(nullptr);
}

// A787: the select's adversarial points - the one-launch kernel must reproduce the reference's cells (the same pools
// in the same rank order, the same tie rule) for ties, zeros, denormals and non-finite scores as for normal ones,
// at every pool count the decode can reach (4 positions a pool; 262,144 pools = the engine's 1M-token ceiling).
bool dsa_select_adversarial(hipStream_t s) {
    bool ok = true;
    const int nvis[] = {16384, 32768, 65536, 131072, 262144};
    const char* kinds[] = {"normal", "all-equal", "relu-zeros", "specials", "three-distinct"};
    for (int nv : nvis) {
        const int top = std::min(kTop, nv), n_sel = kPool * top + kTail, pos = kPool * nv + 2;   // the tail is exercised
        std::vector<float> sc((size_t) nv);
        float* d_sc = dev_copy(sc);
        int *d_a = nullptr, *d_b = nullptr;
        check(hipMalloc(&d_a, (size_t) n_sel * 4), "hipMalloc");
        check(hipMalloc(&d_b, (size_t) n_sel * 4), "hipMalloc");
        for (int kind = 0; kind < 5; ++kind) {
            std::mt19937 rng(0x51u + (uint32_t) nv * 977u + (uint32_t) kind);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int i = 0; i < nv; ++i) {
                float f = nd(rng);
                if (kind == 1) f = 1.0f;
                else if (kind == 2) f = (i & 1) ? 0.0f : f;
                else if (kind == 3) {
                    switch (i % 8) {
                        case 0: f = 0.0f; break;
                        case 1: f = -0.0f; break;
                        case 2: f = std::ldexp(1.0f, -140); break;
                        case 3: f = INFINITY; break;
                        case 4: f = -INFINITY; break;
                        case 5: f = NAN; break;
                        default: break;
                    }
                } else if (kind == 4) f = (float) (i % 3);
                sc[(size_t) i] = f;
            }
            check(hipMemcpy(d_sc, sc.data(), (size_t) nv * 4, hipMemcpyHostToDevice), "H2D");
            hb::dsa_select_config(0);   // the reference's one-block select
            gf::dsa_select(d_sc, nv, kPool, top, n_sel, pos, d_a, s);
            check(hipStreamSynchronize(s), "adv ref");
            for (int mode : {20, 21}) {
                hb::dsa_select_config(mode);
                check(hipMemset(d_b, 0x7f, (size_t) n_sel * 4), "memset");
                gf::dsa_select(d_sc, nv, kPool, top, n_sel, pos, d_b, s);
                check(hipStreamSynchronize(s), "adv mode");
                const auto a = host_copy(d_a, n_sel), b = host_copy(d_b, n_sel);
                size_t cd = 0;
                for (int i = 0; i < n_sel; ++i) cd += a[i] != b[i];
                std::printf("parity dsa_select_adv n_vis=%d top=%d n_sel=%d kind=%-14s mode=%d cells_differ=%zu %s\n", nv,
                            top, n_sel, kinds[kind], mode, cd, cd == 0 ? "PASS" : "FAIL");
                if (cd != 0) ok = false;
            }
        }
        hb::dsa_select_config(0);
        check(hipFree(d_sc), "free");
        check(hipFree(d_a), "free");
        check(hipFree(d_b), "free");
    }
    return ok;
}

// A787: the select's arms alone - the three engine points and the pool counts the one-launch form covers, each arm's
// cells against the reference first, then its time (a reportable SYNTH number needs gap_us >= 2000, A736/A769).
bool dsa_select_arms(hipStream_t s, int gap_us) {
    const char* reg = gap_us > 0 ? "erholt" : "dauerlast";
    struct Pt { int ctx, nv; };
    std::vector<Pt> pts;
    const char* only = std::getenv("MAYA_SEL_ONLY_NVIS");   // a filter for the diagnosis runs
    const int only_nv = only != nullptr ? std::atoi(only) : 0;
    for (int ctx : kPoints) pts.push_back({ctx, 0});
    for (int nv : {16384, 32768, 65536, 131072, 262144}) pts.push_back({kPool * nv, nv});
    if (only_nv > 0) {
        std::vector<Pt> keep;
        for (const Pt& q : pts)
            if (q.nv == 0 ? ((q.ctx + 1) / kPool == only_nv) : q.nv == only_nv) keep.push_back(q);
        pts = keep;
    }
    bool ok = true;
    for (const Pt& pt : pts) {
        DsaPoint P = dsa_point(pt.ctx, pt.nv, 0xa787u + (uint32_t) pt.ctx, 1);
        const int top = P.top, n_sel = P.n_sel;
        hb::dsa_score_config("original");
        dsa_run(P, 0, P.ref, P.ref_cells, s);   // the scores the engine's indexer produces at this point
        check(hipStreamSynchronize(s), "select arms scores");
        hb::dsa_score_config(nullptr);
        hb::dsa_select_config(0);
        check(hipMemset(P.ref_cells, 0x7f, (size_t) n_sel * 4), "memset");
        gf::dsa_select(P.ref, P.n_vis, kPool, top, n_sel, P.ctx, P.ref_cells, s);
        check(hipStreamSynchronize(s), "ref select");
        const auto ref_cells = host_copy(P.ref_cells, n_sel);
        const Timing T0 = time_gap(s, 17, gap_us, [&](int) {
            gf::dsa_select(P.ref, P.n_vis, kPool, top, n_sel, P.ctx, P.ref_cells, s);
        });
        std::printf("FORM name=sel_m0 gap_us=%d regime=%s n=%d n_vis=%d ctx=%d top=%d us_first=%.1f us_min=%.1f "
                    "us_med=%.1f us_max=%.1f wall_us=%.1f\n",
                    T0.gap, reg, T0.n, P.n_vis, P.ctx, top, T0.first, T0.min, T0.med, T0.max, T0.wall);
        for (int mode : {1, 2, 5, 32, 33}) {
            hb::dsa_select_config(mode);
            check(hipMemset(P.cells, 0x7f, (size_t) n_sel * 4), "memset");
            gf::dsa_select(P.ref, P.n_vis, kPool, top, n_sel, P.ctx, P.cells, s);
            check(hipStreamSynchronize(s), "arm select");
            const auto c = host_copy(P.cells, n_sel);
            size_t cd = 0;
            for (int i = 0; i < n_sel; ++i) cd += c[i] != ref_cells[i];
            const bool whole_arm = (mode == 1 || mode == 32);   // (2 and 33 are the radix halves: they write no cells)
            if (cd != 0 && whole_arm) {
                ok = false;
                int shown = 0;
                for (int i = 0; i < n_sel and shown < 12 and whole_arm; ++i)
                    if (c[i] != ref_cells[i]) {
                        std::printf("DIFF n_vis=%d mode=%d cell[%d] got=%d ref=%d\n", P.n_vis, mode, i, c[i], ref_cells[i]);
                        ++shown;
                    }
            }
            const Timing T1 = time_gap(s, 17, gap_us, [&](int) {
                gf::dsa_select(P.ref, P.n_vis, kPool, top, n_sel, P.ctx, P.cells, s);
            });
            std::printf("FORM name=sel_m%d gap_us=%d regime=%s n=%d n_vis=%d ctx=%d top=%d us_first=%.1f us_min=%.1f "
                        "us_med=%.1f us_max=%.1f wall_us=%.1f cells=%d cells_differ=%zu speedup=%.3f %s\n",
                        mode, T1.gap, reg, T1.n, P.n_vis, P.ctx, top, T1.first, T1.min, T1.med, T1.max, T1.wall, n_sel,
                        cd, T0.med / T1.med, cd == 0 ? "bit-exact" : "DIFFERS");
        }
        hb::dsa_select_config(0);
        dsa_free(P);
    }
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    // whole lines: the engine's records go to stderr (unbuffered) while these rows go to stdout - block-buffered into a
    // file, a record landed inside a row (0400Z raw line 354); line-buffered, each row is one write between them
#if defined(_WIN32)
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // (MSVC's CRT has no line buffering, and _IOLBF with size 0 aborts)
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    bool parity_only = false, sweep = false, select_only = false;
    int gap_us = 0;
    if (const char* g = std::getenv("MAYA_ATTN_GAP_US")) gap_us = std::atoi(g);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--parity-only") parity_only = true;
        else if (a == "--sweep") sweep = true;
        else if (a == "--select-only") select_only = true;   // A787: the select arms alone
        else if (a == "--gap-us" && i + 1 < argc) gap_us = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--parity-only] [--sweep] [--gap-us N]\n", argv[0]);
            return 2;
        }
    }
    check(hipSetDevice(0), "GPU 0");
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, 0), "device properties");
    std::printf("GPU 0: %s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    const int lanes = hb::lanes_kind(s);
    std::printf("lanes: %s\n", lanes == 1 ? "dpp" : lanes == 0 ? "shuffles" : "unknown");
    const std::vector<std::string> ds = dsa_shapes(sweep), ms = mla_shapes(sweep);
    bool ok = lanes >= 0 && reduce_parity(s);
    // parity: the three points with two seeds each, then pool counts that end a warp's or a block's run early
    std::vector<bool> d_exact(ds.size(), true), m_exact(ms.size(), true);
    for (int ctx : kPoints)
        for (uint32_t seed : {1u, 2u}) {
            DsaPoint P = dsa_point(ctx, 0, seed * 7919u + (uint32_t) ctx, 1);
            ok &= dsa_parity(P, ds, seed, d_exact, s);
            dsa_free(P);
        }
    for (int n : {1, 7, 9, 513, 1001}) {
        DsaPoint P = dsa_point(4 * n, n, 31u + (uint32_t) n, 1);
        ok &= dsa_parity(P, ds, 31, d_exact, s);
        dsa_free(P);
    }
    for (const char* pattern : {"all", "tail", "chunk"}) {
        MlaInputs M = mla_inputs(pattern, 1, 0x3a11u + (uint32_t) std::strlen(pattern), kRows);
        ok &= mla_parity(M, pattern, ms, m_exact, s);
        mla_free(M);
    }
    if (std::getenv("MAYA_SKIP_ADV") == nullptr)   // A787: the adversarial block (skippable for the timing sweeps)
        ok = dsa_select_adversarial(s) and ok;
    if (select_only) {
        ok = dsa_select_arms(s, gap_us == 0 ? 2000 : gap_us) and ok;
        check(hipStreamDestroy(s), "stream");
        std::printf("glm_attn_bench: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!parity_only) {
        // timed after every parity row; a shape with any differing or non-finite row is printed DIFFERS (and the run FAILs)
        for (int ctx : kPoints) {
            const size_t bytes = (size_t) ((ctx + 1) / kPool) * kK * 4;
            const int copies = (int) std::min<size_t>(128, ((size_t) 256 << 20) / bytes + 1);   // >= 256 MB a round (header)
            DsaPoint P = dsa_point(ctx, 0, 0xc0ffeeu + (uint32_t) ctx, copies);
            std::printf("rotation dsa_score ctx=%d copies=%d bytes=%zu\n", ctx, copies, (size_t) copies * bytes);
            dsa_timing(P, ds, d_exact, s, gap_us);
            dsa_free(P);
        }
        MlaInputs M = mla_inputs("tail", 128, 0x77aau, kRowsCold);
        std::printf("rotation mla_attend sets=128 rows=%d touched=%zu gap_us=%d regime=%s\n", kRowsCold, M.touched,
                    gap_us, gap_us > 0 ? "erholt" : "dauerlast");
        mla_timing(M, ms, m_exact, gap_us, s);
        mla_free(M);
    }
    check(hipStreamDestroy(s), "stream");
    std::printf("glm_attn_bench: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
