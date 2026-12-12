// metal/tests/gdn_parity.cpp - the fused GDN layer step (gdn.metal) against a double-precision CPU reference of the
// native contract, the window properties, and its speed.
//
//   gdn_parity            parity for windows of 1..8 tokens: y, the committed state and conv history; a verify
//                         window leaves the state untouched; its first m outputs are bitwise a fold of m
//   gdn_parity --bench    GPU time per layer: 36 distinct layer states rotated (113 MB, beyond the SLC)
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int S = strata_metal::geo::SS, HK = strata_metal::geo::HK, HV = strata_metal::geo::HV, C = (2 * HK + HV) * S, MAXT = 8;
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
struct Err {
    double se = 0, sr = 0;
    void add(double g, double r) { se += (g - r) * (g - r); sr += r * r; }
    double l2() const { return sr > 0 ? std::sqrt(se / sr) : std::sqrt(se); }
};
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    mtl::Context cx;
    const int lib = cx.compile({"gdn.metal"}, "#define NO_GGML_COMMON 1\n");
    std::printf("device %s\n", cx.device_name().c_str());
    const int LAYERS = bench ? 36 : 1;
    const size_t st_elems = (size_t)S * HV * S;
    mtl::Buffer state = cx.alloc(4 * st_elems * LAYERS), st0 = cx.alloc(4 * st_elems), hist = cx.alloc(4 * C * 3 * LAYERS),
                h0 = cx.alloc(4 * C * 3), qkv = cx.alloc(4 * C * MAXT), al = cx.alloc(4 * HV * MAXT),
                be = cx.alloc(4 * HV * MAXT), z = cx.alloc(4 * HV * S * MAXT), cw = cx.alloc(4 * C * 4),
                dt = cx.alloc(4 * HV), sa = cx.alloc(4 * HV), gm = cx.alloc(4 * S), y = cx.alloc(4 * HV * S * MAXT),
                y2 = cx.alloc(4 * HV * S * MAXT), hist2 = cx.alloc(4 * C * 3 * LAYERS);
    ref::Rng r(17);
    for (size_t i = 0; i < st_elems; ++i) st0.as<float>()[i] = r.sym() * 0.1f;
    for (int i = 0; i < C * 3; ++i) h0.as<float>()[i] = r.sym();
    for (int i = 0; i < C * MAXT; ++i) qkv.as<float>()[i] = r.sym() * 2.0f;
    for (int i = 0; i < HV * MAXT; ++i) { al.as<float>()[i] = r.sym() * 2.0f; be.as<float>()[i] = r.sym() * 2.0f; }
    for (int i = 0; i < HV * S * MAXT; ++i) z.as<float>()[i] = r.sym() * 2.0f;
    for (int i = 0; i < C * 4; ++i) cw.as<float>()[i] = r.sym() * 0.5f;
    for (int i = 0; i < HV; ++i) { dt.as<float>()[i] = r.sym(); sa.as<float>()[i] = -std::exp(r.sym()); }
    for (int i = 0; i < S; ++i) gm.as<float>()[i] = 1.0f + 0.2f * r.sym();
    for (int l = 0; l < LAYERS; ++l) {
        std::memcpy(state.as<float>() + l * st_elems, st0.ptr, 4 * st_elems);
        std::memcpy(hist.as<float>() + l * C * 3, h0.ptr, 4 * C * 3);
    }
    auto disp = [&](const mtl::Pipeline& p, int layer, int commit, const mtl::Buffer& out) {
        GdnArgs a{HK, HV, C, (uint32_t)commit, 1e-6f, 0};
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(state, 4 * st_elems * layer), mtl::Arg::B(hist, 4 * (size_t)C * 3 * layer), mtl::Arg::B(qkv),
                  mtl::Arg::B(al), mtl::Arg::B(be), mtl::Arg::B(z), mtl::Arg::B(cw), mtl::Arg::B(dt), mtl::Arg::B(sa),
                  mtl::Arg::B(gm), mtl::Arg::B(out), mtl::Arg::V(a), mtl::Arg::B(hist2, 4 * (size_t)C * 3 * layer)};
        d.grid[0] = HV;
        d.tg[0] = std::getenv("GDN_IB8") ? 1024 : 512;
        return d;
    };
    {
        // every specialization the engine launches (GDN_NTOK 1..8): an M2 Max gave 448 for ntok >= 2 (#2323)
        const char* kn = std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step";
        const int need = std::getenv("GDN_IB8") ? 1024 : 512;
        int low = 0;
        for (int nt = 1; nt <= 8; ++nt) {
            mtl::Pipeline pn = cx.pipeline(lib, kn, mtl::Constants().i(2, nt));
            std::printf("%s pipeline GDN_NTOK %d: max %d threads per threadgroup (the kernel needs %d)%s\n", kn, nt, pn.max_threads,
                        need, pn.max_threads < need ? "  TOO FEW" : "");
            low += pn.max_threads < need;
        }
        if (low) {
            std::printf("gdn parity: %d specialization(s) cannot run with %d threads on this GPU: FAIL\n", low, need);
            return 1;
        }
    }
    if (bench) {
        for (int nt : {1, 2, 3, 4}) {
            const char* kn = std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step";
            mtl::Pipeline p = cx.pipeline(lib, kn, mtl::Constants().i(2, nt));
            for (int commit : {1, 0}) {
                std::vector<mtl::Dispatch> ds;
                for (int k = 0; k < 72; ++k) ds.push_back(disp(p, k % LAYERS, commit, y));
                cx.warm(ds, 0.1);
                std::vector<double> t;
                for (int i = 0; i < 7; ++i) t.push_back(cx.run(ds) / 72);
                const double m = median(t), bytes = 4.0 * st_elems * (commit ? 2 : 1);
                std::printf("gdn_step ntok %d %-7s %7.2f us per layer  state %.1f MB at %6.1f GB/s  (x36 layers: %.3f ms)\n",
                            nt, commit ? "commit" : "verify", m * 1e6, bytes / 1e6, bytes / m / 1e9, 36 * m * 1e3);
            }
        }
        return 0;
    }
    // Check every prepared activation plane, including the half planes
    // and per-16 sums. Give slots distinct input states and histories.
    if (!std::getenv("GDN_IB8")) {
        using A = mtl::Arg;
        const int plane = MAXT * HV * S;
        auto inputs = cx.alloc(qkv.bytes), raw = cx.alloc(y.bytes);
        auto expected = cx.alloc(plane * 24), actual = cx.alloc(expected.bytes);
        auto info = cx.alloc(52 * 4), states = cx.alloc(3 * st_elems * 4), histories = cx.alloc(6 * C * 3 * 4);
        auto* ri = info.as<uint32_t>();
        ri[5] = (uint32_t) st_elems;
        ri[6] = C * 3;
        for (int g = 0; g < 3; ++g) {
            ri[40 + 4 * g] = (g + 1) % 3;
            ri[41 + 4 * g] = 2 * g;
            ri[42 + 4 * g] = g % 2;
            ri[43 + 4 * g] = 2;
        }
        ref::Rng gen(87);
        for (size_t i = 0; i < 3 * st_elems; ++i) states.as<float>()[i] = gen.sym() * 0.1f;
        for (int i = 0; i < 6 * C * 3; ++i) histories.as<float>()[i] = gen.sym();
        constexpr int groups = 3, rows = 6;
        const GdnArgs a{HK, HV, C, 0, 1e-6f, plane};
        auto strip = cx.pipeline(lib, "gdn_pair_strip");
        auto prep = cx.pipeline(lib, "gdn_pair_prep");
        for (bool half : {false, true}) {
            auto step = cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 2).b(31, true).b(25, half));
            auto norm = cx.pipeline(lib, "gdn_pair_norm", mtl::Constants().b(25, half));
            auto full = disp(step, 0, 0, expected);
            full.args[0] = A::B(states);
            full.args[1] = full.args[12] = A::B(histories);
            full.args[11] = A::V(a);
            full.grid[1] = groups;
            mtl::Dispatch conv, rec, out;
            conv.p = &prep;
            conv.args = {A::B(histories), A::B(qkv), A::B(cw), A::B(inputs), A::V(a)};
            conv.grid[0] = C / S;
            conv.grid[1] = rows;
            rec.p = &strip;
            rec.args = {A::B(states), A::B(inputs), A::B(al), A::B(be), A::B(dt), A::B(sa), A::B(raw), A::V(a)};
            rec.grid[0] = 4 * HV;
            rec.grid[1] = groups;
            for (auto* d : {&full, &conv, &rec}) d->args.push_back(A::B(info));
            out.p = &norm;
            out.args = {A::B(raw), A::B(z), A::B(gm), A::B(actual), A::V(a)};
            out.grid[0] = HV * rows;
            conv.tg[0] = rec.tg[0] = out.tg[0] = 128;
            std::memset(expected.ptr, 0xff, expected.bytes);
            std::memset(actual.ptr, 0xff, actual.bytes);
            cx.run_graph({full, conv, rec, out});
            if (std::memcmp(expected.ptr, actual.ptr, expected.bytes)) {
                std::fprintf(stderr, "GDN strip output differs (pairs half=%d)\n", int(half));
                return 1;
            }
        }
    }
    // Three slots each verify a pair. Replay different accepted prefixes,
    // splitting the command buffer between verify and commit.
    {
        const char* kn = std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step";
        auto variable = cx.pipeline(lib, kn, mtl::Constants().i(2, 1).b(31, true));
        auto paired = cx.pipeline(lib, kn, mtl::Constants().i(2, 2).b(31, true));
        auto fold = cx.pipeline(lib, kn, mtl::Constants().i(2, 1).b(31, true).b(32, true));
        auto info = cx.alloc(52 * 4), keep = cx.alloc(52 * 4);
        auto states = cx.alloc(3 * st_elems * 4), histories = cx.alloc(6 * C * 3 * 4);
        auto* ri = info.as<uint32_t>();
        ri[5] = (uint32_t) st_elems;
        ri[6] = C * 3;
        for (int g = 0; g < 3; ++g) {
            ri[40 + 4 * g] = (g + 1) % 3;
            ri[41 + 4 * g] = 2 * g;
            ri[42 + 4 * g] = g % 2;
            ri[43 + 4 * g] = 2;
        }
        std::memcpy(keep.ptr, info.ptr, info.bytes);
        keep.as<uint32_t>()[47] = 1;
        auto replay = [&](const mtl::Pipeline& verify, const mtl::Pipeline& commit, size_t split, bool async = false) {
            for (int g = 0; g < 3; ++g) {
                std::memcpy(states.as<float>() + g * st_elems, st0.ptr, st0.bytes);
                for (int h = 0; h < 2; ++h)
                    std::memcpy(histories.as<float>() + (2 * g + h) * C * 3, h0.ptr, h0.bytes);
            }
            auto step = disp(verify, 0, 0, y);
            auto apply = disp(commit, 0, 1, y2);
            for (auto* d : {&step, &apply}) {
                d->args[0] = mtl::Arg::B(states);
                d->args[1] = d->args[12] = mtl::Arg::B(histories);
                d->args.push_back(mtl::Arg::B(d == &step ? info : keep));
                d->grid[1] = 3;
            }
            if (async) {
                auto other = cx.pipeline(lib, kn, mtl::Constants().i(2, 1));
                auto scratch = cx.alloc(y.bytes);
                cx.run({step});
                void* work = cx.run_graph_async({apply});
                // A separate state and output on the main queue, as in MTP.
                cx.run({disp(other, 0, 0, scratch)});
                cx.wait_async(work);
            } else {
                cx.run_graph({step, apply}, 2, split);
            }
        };
        replay(variable, variable, 0);
        std::vector<float> ss(states.as<float>(), states.as<float>() + 3 * st_elems);
        std::vector<float> hh(histories.as<float>(), histories.as<float>() + 6 * C * 3);
        std::vector<float> yy(y.as<float>(), y.as<float>() + 6 * HV * S);
        for (bool async : {false, true}) {
            std::memset(y.ptr, 0xff, y.bytes);
            replay(paired, fold, 1, async);
            if (std::memcmp(states.ptr, ss.data(), states.bytes) || std::memcmp(histories.ptr, hh.data(), histories.bytes) ||
                std::memcmp(y.ptr, yy.data(), yy.size() * sizeof(float))) {
                std::fprintf(stderr, "paired GDN verification or mixed-prefix fold differs (async=%d)\n", int(async));
                return 1;
            }
        }
    }
    int fails = 0;
    for (int nt = 1; nt <= MAXT; ++nt) {
        mtl::Pipeline p = cx.pipeline(lib, std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step", mtl::Constants().i(2, nt));
        // determinism: the same verify call three times
        {
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            std::memcpy(hist.ptr, h0.ptr, 4 * C * 3);
            cx.run({disp(p, 0, 0, y2)});
            std::vector<float> first((float*)y2.ptr, (float*)y2.ptr + HV * S * nt);
            int diff = 0;
            for (int k = 0; k < 2; ++k) {
                cx.run({disp(p, 0, 0, y2)});
                diff += std::memcmp(first.data(), y2.ptr, 4 * HV * S * nt) != 0;
            }
            if (diff) std::printf("  ntok %d: NOT deterministic (%d of 2 repeats differ)\n", nt, diff);
        }
        // verify: state untouched
        std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
        std::memcpy(hist.ptr, h0.ptr, 4 * C * 3);
        cx.run({disp(p, 0, 0, y2)});
        const bool untouched = std::memcmp(state.ptr, st0.ptr, 4 * st_elems) == 0 && std::memcmp(hist.ptr, h0.ptr, 4 * C * 3) == 0;
        cx.run({disp(p, 0, 1, y)});
        const bool same_y = std::memcmp(y.ptr, y2.ptr, 4 * HV * S * nt) == 0;
        // the reference
        std::vector<double> Sd(st_elems), Hd(C * 3);
        for (size_t i = 0; i < st_elems; ++i) Sd[i] = st0.as<float>()[i];
        for (int i = 0; i < C * 3; ++i) Hd[i] = h0.as<float>()[i];
        Err ey, es, eh;
        for (int t = 0; t < nt; ++t) {
            std::vector<double> cv(C);
            for (int c = 0; c < C; ++c) {
                const double in = qkv.as<float>()[t * C + c];
                double s = Hd[c * 3] * cw.as<float>()[c * 4] + Hd[c * 3 + 1] * cw.as<float>()[c * 4 + 1] +
                           Hd[c * 3 + 2] * cw.as<float>()[c * 4 + 2] + in * cw.as<float>()[c * 4 + 3];
                cv[c] = s / (1.0 + std::exp(-s));
                Hd[c * 3] = Hd[c * 3 + 1];
                Hd[c * 3 + 1] = Hd[c * 3 + 2];
                Hd[c * 3 + 2] = in;
            }
            for (int hh = 0; hh < 2 * HK; ++hh) {
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += cv[hh * S + i] * cv[hh * S + i];
                const double rs = 1.0 / std::sqrt(ss / S + 1e-6 / S);
                for (int i = 0; i < S; ++i) cv[hh * S + i] = cv[hh * S + i] * rs / std::sqrt((double)S);
            }
            for (int h = 0; h < HV; ++h) {
                const int hk = h % HK;
                const double* q = &cv[hk * S];
                const double* k = &cv[HK * S + hk * S];
                const double* v = &cv[2 * HK * S + h * S];
                const double av = (double)al.as<float>()[t * HV + h] + dt.as<float>()[h];
                const double sp = av > 20 ? av : std::log1p(std::exp(av));
                const double g = std::exp(sp * sa.as<float>()[h]);
                const double b = 1.0 / (1.0 + std::exp(-(double)be.as<float>()[t * HV + h]));
                std::vector<double> o(S);
                for (int jj = 0; jj < S; ++jj) {
                    double kv = 0;
                    for (int i = 0; i < S; ++i) kv += Sd[((size_t)i * HV + h) * S + jj] * k[i];
                    const double delta = (v[jj] - g * kv) * b;
                    double acc = 0;
                    for (int i = 0; i < S; ++i) {
                        double& sv = Sd[((size_t)i * HV + h) * S + jj];
                        sv = g * sv + k[i] * delta;
                        acc += sv * q[i];
                    }
                    o[jj] = acc / std::sqrt((double)S);
                }
                double ss = 0;
                for (int jj = 0; jj < S; ++jj) ss += o[jj] * o[jj];
                const double rs = 1.0 / std::sqrt(ss / S + 1e-6);
                for (int jj = 0; jj < S; ++jj) {
                    const double zz = z.as<float>()[t * HV * S + h * S + jj];
                    ey.add(y.as<float>()[t * HV * S + h * S + jj], o[jj] * rs * gm.as<float>()[jj] / (1.0 + std::exp(-zz)));
                }
            }
        }
        for (size_t i = 0; i < st_elems; ++i) es.add(state.as<float>()[i], Sd[i]);
        for (int i = 0; i < C * 3; ++i) eh.add(hist2.as<float>()[i], Hd[i]);
        // A state-only replay must commit exactly the same state and history.
        {
            auto fold = cx.pipeline(lib, std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step",
                                    mtl::Constants().i(2, nt).b(32, true));
            std::vector<float> expected(state.as<float>(), state.as<float>() + st_elems);
            std::vector<float> history(hist2.as<float>(), hist2.as<float>() + C * 3);
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            std::memset(hist2.ptr, 0xff, 4 * C * 3);
            std::memset(y2.ptr, 0, y2.bytes);
            void* work = cx.run_graph_async({disp(fold, 0, 1, y2)});
            cx.wait_async(work);
            if (std::memcmp(state.ptr, expected.data(), 4 * st_elems) ||
                std::memcmp(hist2.ptr, history.data(), 4 * C * 3) ||
                std::any_of(y2.as<float>(), y2.as<float>() + HV * S * nt, [](float v) { return v != 0; })) {
                std::fprintf(stderr, "state-only GDN fold differs at ntok %d\n", nt);
                return 1;
            }
        }
        // fold property: a window of nt + 1 tokens (no commit) gives bitwise the same first nt outputs
        bool prefix = true;
        if (nt < MAXT) {
            mtl::Pipeline p2 = cx.pipeline(lib, std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step", mtl::Constants().i(2, nt + 1));
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            std::memcpy(hist.ptr, h0.ptr, 4 * C * 3);
            cx.run({disp(p2, 0, 0, y2)});
            prefix = std::memcmp(y.ptr, y2.ptr, 4 * HV * S * nt) == 0;
        }
        // partial commit (commit = 0x100 | k): the state and history after the first k tokens, bitwise those of a
        // k-token commit; y bitwise the verify window's
        bool partial = true;
        for (int k = 1; k < nt; ++k) {
            mtl::Pipeline pk = cx.pipeline(lib, std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step", mtl::Constants().i(2, k));
            mtl::Pipeline pn = cx.pipeline(lib, std::getenv("GDN_IB8") ? "gdn_step8" : "gdn_step", mtl::Constants().i(2, nt));
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            std::memcpy(hist.ptr, h0.ptr, 4 * C * 3);
            cx.run({disp(pk, 0, 1, y2)});
            std::vector<float> sk(state.as<float>(), state.as<float>() + st_elems), hk(hist2.as<float>(), hist2.as<float>() + C * 3);
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            cx.run({disp(pn, 0, 0, y)});
            std::vector<float> yv(y.as<float>(), y.as<float>() + HV * S * nt);
            std::memcpy(state.ptr, st0.ptr, 4 * st_elems);
            std::memset(hist2.ptr, 0xFF, 4 * C * 3);
            cx.run({disp(pn, 0, 0x100 | k, y2)});
            partial = partial && std::memcmp(state.ptr, sk.data(), 4 * st_elems) == 0 &&
                      std::memcmp(hist2.ptr, hk.data(), 4 * C * 3) == 0 && std::memcmp(y2.ptr, yv.data(), 4 * HV * S * nt) == 0;
        }
        const bool ok = untouched && same_y && prefix && partial && ey.l2() < 1e-5 && es.l2() < 1e-5 && eh.l2() == 0;
        fails += !ok;
        std::printf("gdn parity ntok %d: y rel L2 %.2e, state %.2e, history %.1e; verify leaves state: %s, verify y == "
                    "commit y: %s, first %d of a longer window bitwise: %s, partial commits bitwise: %s  %s\n", nt, ey.l2(), es.l2(),
                    eh.l2(), untouched ? "yes" : "NO", same_y ? "yes" : "NO", nt, prefix ? "yes" : "NO", partial ? "yes" : "NO",
                    ok ? "PASS" : "FAIL");
    }
    std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
