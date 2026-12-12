// Qwen4 Metal decode: compare the plan's grouped dots with the one-pair kernels.
// No model needed. Run q4m_plan_parity [--bench] on an Apple GPU.
// Use --prompt on an M5 with the Metal 4 matrix kernels.
// Use --draft to check draft selection and probability over the entire configured head.
#include "mtl_rt.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

namespace {
constexpr int N = 2048, FF = 512, K = 8, MAX_T = 8, PAIRS = K * MAX_T;
constexpr int GEXP = 16, GSTART = GEXP + 128, ETOK = GSTART + 132;
struct Desc { uint64_t off; int gu, dn, dn_off, bytes; };
struct Args { int base, topk, embd, ff, tokens, sxd; };
constexpr int block[] = {0, 58, 70, 102, 134, 166, 198, 70, 262};

int check_draft(mtl::Context& ctx) {
    using A = mtl::Arg;
    auto src = std::filesystem::path(__FILE__).parent_path().parent_path() / "src/engine/msl/mtp_chain.metal";
    const int lib = ctx.compile({"quant.metal", "units.metal", src.string()});
    const int sample = ctx.compile({"sample.metal"}, "#define NO_GGML_COMMON 1\n");
    auto part = ctx.pipeline(sample, "argmax_part"), final = ctx.pipeline(sample, "argmax_final");
    auto pick = ctx.pipeline(lib, "mtp_pick");
    constexpr uint32_t rows = 106299, parts = 120;
    struct ArgArgs { uint32_t nv, parts; };
    struct PickArgs { uint32_t nv, j, use_map; };
    auto logits = ctx.alloc(rows * sizeof(float)), map = ctx.alloc(rows * sizeof(int));
    auto pv = ctx.alloc(parts * sizeof(float)), pi = ctx.alloc(parts * sizeof(int));
    auto index = ctx.alloc(sizeof(int)), ids = ctx.alloc(2 * sizeof(int)), probs = ctx.alloc(2 * sizeof(float));
    auto* scores = logits.as<float>();
    for (uint32_t i = 0; i < rows; ++i) map.as<int>()[i] = rows - 1 - i;
    // Competing rows in one former screening bucket, including an extended
    // vocabulary winner and a tie. Every other row contributes to softmax.
    for (uint32_t nv : {1u, 31u, 32u, 33u, 1025u, rows}) {
        for (uint32_t mapped : {0u, 1u}) for (uint32_t j : {0u, 1u}) {
            std::fill_n(scores, nv, -7.0f);
            if (nv > 1) scores[nv - 1 - (nv + 31) / 32] = 4.0f;
            scores[nv - 1] = j ? 4.0f : 4.001f;
            const int best = int(std::max_element(scores, scores + nv) - scores);
            const int expected = mapped ? map.as<int>()[best] : best;
            double sum = 0;
            for (uint32_t i = 0; i < nv; ++i) sum += std::exp(double(scores[i]) - scores[best]);
            const ArgArgs args{nv, parts};
            mtl::Dispatch a, b, c;
            a.p = &part;
            a.grid[0] = parts;
            a.tg[0] = 256;
            a.args = {A::B(logits), A::B(pv), A::B(pi), A::V(args)};
            b.p = &final;
            b.tg[0] = 256;
            b.args = {A::B(pv), A::B(pi), A::B(index), A::V(args)};
            c.p = &pick;
            c.tg[0] = 1024;
            c.args = {A::B(logits), A::B(index), A::B(map), A::B(ids), A::B(probs), A::V(PickArgs{nv, j, mapped})};
            ids.as<int>()[j] = -1;
            probs.as<float>()[j] = NAN;
            ctx.run({a, b, c});
            const double p = probs.as<float>()[j];
            if (index.as<int>()[0] != best || ids.as<int>()[j] != expected || !std::isfinite(p) ||
                std::abs(p * sum - 1.0) > 1e-5) {
                std::fprintf(stderr, "draft nv=%u map=%u j=%u: token %d vs %d, p %.9g vs %.9g\n",
                             nv, mapped, j, ids.as<int>()[j], expected, p, 1.0 / sum);
                return 1;
            }
        }
    }
    std::puts("Qwen4 draft parity passed");
    return 0;
}

// Run the same ragged tiles through the generic and single-plane prompt
// pipelines. Cover all S_K codes, including both that use threadgroup tables.
int check_prompt(mtl::Context& ctx) {
    using A = mtl::Arg;
    const int lib = ctx.compile({"sk_codes.metal", "q4m_moe.metal", "q4m_mm.metal"});
    constexpr int experts = 8, rows = experts * 64;
    auto desc = ctx.alloc(experts * sizeof(Desc)), tiles = ctx.alloc(experts * 2 * sizeof(int));
    auto pairs = ctx.alloc(2 * tiles.bytes);
    auto weights = ctx.alloc(experts * (2 * FF + 3 * FF * N / 256 * block[8]));
    auto input = ctx.alloc(rows * N * 2);
    auto base = ctx.alloc(rows * N * 4), test = ctx.alloc(base.bytes);
    std::mt19937 rng(59);
    uint64_t off = 0;
    for (int e = 0; e < experts; ++e) {
        const int code = e + 1, bytes = block[code], matrix = FF * N / 256 * bytes;
        desc.as<Desc>()[e] = {off, code, code, 2 * FF + 2 * matrix, 2 * FF + 3 * matrix};
        auto data = weights.as<uint8_t>() + off;
        std::fill_n(reinterpret_cast<uint16_t*>(data), FF, 0x3c00);
        data += 2 * FF;
        for (int i = 0; i < 3 * matrix; i += bytes) {
            data[i] = 0;
            data[i + 1] = 0x18;
            for (int j = 2; j < bytes; ++j)
                data[i + j] = code == 1 && j >= 6 ? rng() % 243 : rng() & 255;
        }
        off += 2 * FF + 3 * matrix;
    }
    for (int i = 0; i < rows * N; ++i) input.as<uint16_t>()[i] = (rng() & 0x83ffu) | 0x2c00;
    struct PromptArgs { int layer, embd, ff, hl; };
    const PromptArgs args{0, N, FF, 0};
    for (bool down : {false, true}) {
        const std::string name = down ? "q4m_mm_dn_4_32_32_4" : "q4m_mm_gu_4_16_32_4";
        auto regular = ctx.pipeline(lib, name);
        auto single = ctx.pipeline(lib, name, mtl::Constants().b(43, true));
        auto paired = ctx.pipeline(lib, down ? "q4m_mm_dn_2_32_32_4" : "q4m_mm_gu_2_32_32_4", mtl::Constants().b(43, true));
        const int width = down ? N : FF;
        for (int step = 0; step < 4; ++step) {
            int count = 0, nt = 0;
            for (int e = 0; e < experts; ++e) {
                const int sub = 1 + (e + step) % 4;
                tiles.as<int>()[2 * e] = (sub << 16) | e;
                tiles.as<int>()[2 * e + 1] = count;
                for (int offset = 0; offset < sub; offset += 2) {
                    pairs.as<int>()[2 * nt] = (std::min(2, sub - offset) << 16) | e;
                    pairs.as<int>()[2 * nt + 1] = count + 16 * offset;
                    ++nt;
                }
                count += 16 * sub;
            }
            std::memset(base.ptr, 0xff, base.bytes);
            std::memset(test.ptr, 0, test.bytes);
            mtl::Dispatch d;
            d.p = &regular;
            d.grid[0] = width / (down ? 128 : 64);
            d.grid[1] = experts;
            d.tg[0] = 128;
            d.args = {A::B(weights), A::B(desc), A::B(input), A::B(base), A::B(tiles), A::V(args)};
            ctx.run({d});
            d.p = &single;
            d.args[3] = A::B(test);
            ctx.run({d});
            if (!std::isfinite(base.as<float>()[0]) || std::memcmp(base.ptr, test.ptr, count * width * sizeof(float))) {
                std::fprintf(stderr, "%s prompt projection differs at rotation %d\n", name.c_str(), step);
                return 1;
            }
            std::memset(test.ptr, 0, test.bytes);
            d.p = &paired;
            d.grid[0] = width / 128;
            d.grid[1] = nt;
            d.args[4] = A::B(pairs);
            ctx.run({d});
            if (std::memcmp(base.ptr, test.ptr, count * width * sizeof(float))) {
                std::fprintf(stderr, "%s two-subtile projection differs at rotation %d\n", name.c_str(), step);
                return 1;
            }
        }
    }
    std::puts("Qwen4 prompt parity passed");
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--draft") {
        mtl::Context ctx;
        return check_draft(ctx);
    }
    const bool bench = argc == 2 && std::string(argv[1]) == "--bench";
    if (argc == 2 && std::string(argv[1]) == "--prompt") {
        mtl::Context ctx;
        if (!ctx.supports_metal4() || !ctx.has_family_apple(10)) return 77;
        return check_prompt(ctx);
    }
    if (argc != 1 && !bench) {
        std::fprintf(stderr, "usage: q4m_plan_parity [--bench|--prompt|--draft]\n");
        return 2;
    }
    mtl::Context ctx;
    const int lib = ctx.compile({"sk_codes.metal", "q4m_moe.metal"});
    using A = mtl::Arg;
    auto desc = ctx.alloc(PAIRS * sizeof(Desc));
    auto ids = ctx.alloc(PAIRS * sizeof(int));
    auto plan = ctx.alloc((ETOK + PAIRS) * sizeof(int));
    auto weights = ctx.alloc(PAIRS * (2 * FF + 3 * FF * N / 256 * block[8]));
    auto x = ctx.alloc(PAIRS * N * sizeof(float));
    auto ref = ctx.alloc(x.bytes), out = ctx.alloc(x.bytes), input = ctx.alloc(x.bytes);
    std::mt19937 rng(123);
    for (int i = 0; i < PAIRS * N; ++i) x.as<float>()[i] = float(int(rng() % 201) - 100) / 128;
    auto two_rows_solo = ctx.pipeline(lib, "q4m_moe_dn_p2", mtl::Constants().i(40, 3).b(41, true));
    auto two_rows = ctx.pipeline(lib, "q4m_moe_dn_p2", mtl::Constants().i(40, 6).b(41, true));
    for (bool down : {false, true}) {
        const std::string name = down ? "q4m_moe_dn" : "q4m_moe_gu";
        auto pair = ctx.pipeline(lib, name), grouped = ctx.pipeline(lib, name + "_p");
        auto small = ctx.pipeline(lib, name + "_p", mtl::Constants().i(40, 3));
        auto six = ctx.pipeline(lib, name + "_p", mtl::Constants().i(40, 6).b(41, true));
        const int rows = down ? N : 2 * FF;
        // Exercise every code at every group width, then mix shared and token-specific experts.
        for (int shared : {K, 3}) for (int t = 1; t <= MAX_T; ++t) {
            const bool mixed = shared < K;
            const int groups = shared + (K - shared) * t;
            for (int i = 0; i < t * K; ++i) {
                const int k = (i % K + i / K) % K;
                ids.as<int>()[i] = k < shared ? k : k + (i / K) * (K - shared);
            }
            int count = 0, order[PAIRS];
            uint64_t off = 0;
            const int sxd = mixed ? 1 : t % 2;
            for (int e = 0; e < groups; ++e) {
                plan.as<int>()[GEXP + e] = e;
                plan.as<int>()[GSTART + e] = count;
                for (int p = 0; p < t * K; ++p) if (ids.as<int>()[p] == e) {
                    plan.as<int>()[ETOK + count] = p / K;
                    order[count++] = p;
                }
                constexpr int mix[] = {8, 5, 6, 6};
                const int code = mixed ? mix[e % 4] : e + 1;
                const int size = block[code] * FF * N / 256;
                const int prefix = sxd * 2 * FF;
                desc.as<Desc>()[e] = {off, code, code, prefix + 2 * size, prefix + 3 * size};
                auto data = weights.as<uint8_t>() + off + prefix + (down ? 2 * size : 0);
                for (int i = 0; i < (down ? size : 2 * size); i += block[code]) {
                    data[i] = 0;
                    data[i + 1] = 0x24; // finite fp16 scale
                    for (int j = 2; j < block[code]; j += 4) {
                        const uint32_t bits = rng();
                        std::memcpy(data + i + j, &bits, sizeof bits);
                    }
                }
                off += prefix + 3 * size;
            }
            plan.as<int>()[GSTART + groups] = count;
            const Args args{0, K, N, FF, t, sxd};
            mtl::Dispatch d;
            d.tg[0] = 128;
            d.grid[0] = rows / 4;
            d.grid[1] = groups;
            d.p = t <= 3 ? &small : t <= 6 ? &six : &grouped;
            d.args = {A::B(weights), A::B(desc), A::B(plan), A::B(x), A::B(out), A::V(args)};
            std::memset(out.ptr, 0xff, out.bytes);
            ctx.run({d});
            if (t <= 6) {
                auto wide = d;
                wide.p = &grouped;
                wide.args[4] = A::B(ref);
                ctx.run({wide});
                if (std::memcmp(out.ptr, ref.ptr, count * rows * sizeof(float))) {
                    std::fprintf(stderr, "%s T=%d short and wide pipelines differ\n", name.c_str(), t);
                    return 1;
                }
            }
            if (down && (t == 2 || t == 3 || t == 4 || t == 6)) {
                auto paired = d;
                paired.p = t <= 3 ? &two_rows_solo : &two_rows;
                paired.grid[0] = rows / 8;
                paired.args[4] = A::B(ref);
                std::memset(ref.ptr, 0xff, ref.bytes);
                ctx.run({paired});
                if (std::memcmp(out.ptr, ref.ptr, count * rows * sizeof(float))) {
                    std::fprintf(stderr, "%s T=%d two-row projection differs\n", name.c_str(), t);
                    return 1;
                }
            }
            // The down projection takes its input in plan order. Undo that permutation for the reference.
            if (down) {
                for (int i = 0; i < count; ++i)
                    std::memcpy(input.as<float>() + order[i] * FF, x.as<float>() + i * FF, FF * sizeof(float));
            }
            auto r = d;
            r.p = &pair;
            r.grid[1] = count;
            r.args = {A::B(weights), A::B(desc), A::B(ids), A::B(down ? input : x), A::B(ref), A::V(args)};
            ctx.run({r});
            for (int i = 0; i < count; ++i) {
                const float* result = out.as<float>() + i * rows;
                if (!std::isfinite(result[0]) || std::memcmp(result, ref.as<float>() + order[i] * rows, rows * sizeof(float))) {
                    std::fprintf(stderr, "%s T=%d entry=%d differs\n", name.c_str(), t, i);
                    return 1;
                }
            }
            if (bench && mixed) {
                std::vector<double> times;
                for (int i = 0; i < 15; ++i) times.push_back(ctx.run({d}, 32) * 1e6 / 32);
                std::sort(times.begin(), times.end());
                std::printf("%s T=%d %.2f us\n", name.c_str(), t, times[times.size() / 2]);
            }
        }
    }
    std::puts("Qwen4 plan parity passed");
}
