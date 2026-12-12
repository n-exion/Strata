#!/usr/bin/env python3
"""Exercise production pc_setup allocations on Metal without loading a model.

Extract the actual buffer declaration, geometry and complete allocation method into
a Window shim; use the real Metal allocator. By default allocations and frees run
without a caller-provided autorelease pool, as on the engine's worker threads.
Observer-only pools never surround those allocations.

--drain-allocation-pools is an explicit ownership-only diagnostic. It hides missing
allocator pools and must not be used as evidence of end-to-end memory reclamation.
--source-ref selects another source revision without replacing the linked runtime.
"""

import argparse
import os
import pathlib
import re
import subprocess
import tempfile


def section(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--runtime", type=pathlib.Path, required=True)
    parser.add_argument("--runtime-core", type=pathlib.Path, help="mtl_rt_core (the runtime face moved there from mtl_rt)")
    parser.add_argument("--build-dir", type=pathlib.Path, required=True)
    parser.add_argument("--geometry-dir", type=pathlib.Path, help="Include directory for the build's selected model shape")
    parser.add_argument("--source-ref", help="source revision for a negative control")
    parser.add_argument("--drain-allocation-pools", action="store_true")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]

    def read(path):
        if args.source_ref:
            return subprocess.check_output(
                ["git", "show", f"{args.source_ref}:{path}"], cwd=root, text=True
            )
        return (root / path).read_text(encoding="utf-8")

    window = read("metal/src/engine/window.cpp")
    chain = read("metal/src/engine/prompt_chain.inc")
    buffers = section(window, "struct PromptBufs {", "// The vision path")
    geometry = section(window, "constexpr int N =", "constexpr int P_MAXE")
    constants = section(chain, "constexpr int PC_QB", "struct PcDqArgs")
    # pc_setup alone: main defines further Window members after it (pc_kprof)
    start = chain.index("bool Window::pc_setup(int C)")
    setup = chain[start:chain.index("\n}\n", start) + 3]
    dense = section(chain, "    struct PendingDense {", "    auto rot16 =") if "pc_dense_" in chain else ""
    # pc_setup compiles its libraries with the prelude main derives from the model's down experts.
    prelude = re.search(r"std::string kq_down_prelude\(const gguf::File& f\) \{.*?\n\}\n", window, re.S).group(0)

    # Enumerate actual members, independently of the fix's ownership vector.
    declaration = re.search(r"mtl::Buffer\s+([^;]+);", buffers)
    if declaration is None:
        raise RuntimeError("PromptBufs no longer has the expected buffer declaration")
    names = []
    for field in declaration.group(1).split(","):
        match = re.fullmatch(r"\s*(\w+)(?:\[(\d+)\])?\s*", field)
        if match is None:
            raise RuntimeError(f"unrecognized buffer member: {field!r}")
        name, count = match.groups()
        if count:
            names.extend(f"{name}[{i}]" for i in range(int(count)))
        else:
            names.append(name)

    harness = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mtl_rt.h"
#include "gguf_lite.h"
#include "ref_quant.h"
#include "engine/msl_libs.h"
#include "strata/kernels/ngram.hpp"   // NG_HIST, in the geometry block
#include "strata/core/q4_arch_switch.hpp"   // q4_arch_flag, read by pc_setup (Q4M_PF_SG)
#include <mach/mach.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <set>
#include <vector>

namespace geo = strata_metal::geo;
@GEOMETRY@
@CONSTANTS@
@BUFFERS@
@PRELUDE@
static size_t workspace_limit = SIZE_MAX;
static size_t pc_optional_bytes(const mtl::Context&) { return workspace_limit; }
static bool fused_inputs = false;
static bool gdn_fused_inputs(const std::string&) { return fused_inputs; }
double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Window {
    mtl::Context* cx_;
    PromptBufs pb_;
    int64_t max_cells_ = 131200;
    bool had_on_ = false;
    bool layout_k4 = false;
    int nexp_ = 512;
    bool mtp_on_ = false;
    bool mtp_ovl_ = false;
    bool sx_on_ = false;
    bool fast_decode_ = false;   // no resident Ultra weights in this fixture
    bool rot_ = false;     // qwen4exp.dense_rot: no rotated dense weights in this fixture
    int lmm_ = -1;
    int lsx_ = -1;
    gguf::Tensor gate;
    gguf::File f_;   // no tensors: kq_down_prelude gives the default prelude
    // Metadata-only fixtures; no M5 kernels or Gyro model are executed.
    bool coop_k4() { return layout_k4; }
    const gguf::Tensor& T(const std::string&) const { return gate; }
    bool pc_setup(int C);
};
@SETUP@

bool setup(Window& w, int capacity) {
    if (@DRAIN@) {
        @autoreleasepool { return w.pc_setup(capacity); }
    }
    return w.pc_setup(capacity);
}

bool require(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    return ok;
}

double footprint_mib() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return -1;
    return info.phys_footprint / 1048576.0;
}

bool scenario(mtl::Context& cx, bool had, bool k4, int type) {
    Window w{&cx};
    w.had_on_ = had;
    w.layout_k4 = k4;
    w.gate.type = type;
    std::array<mtl::Buffer*, @COUNT@> all{@REFERENCES@};
    if (!setup(w, 64)) return false;
    std::vector<mtl::Buffer*> buffers;
    bool allocated = true;
    for (auto* buffer : all) {
        @OPTIONAL_MIXR@
        allocated = allocated && buffer->handle != nullptr;
        buffers.push_back(buffer);
    }
    if (!require(allocated, "every required workspace member allocated")) return false;
    std::printf("fixture had=%d k4=%d type=%d; %zu live prompt buffers; footprint %.1f MiB\n",
                had, k4, type, buffers.size(), footprint_mib());
    const std::array<int, 3> libraries{w.pb_.lib, w.pb_.lgdn, w.pb_.lqsa};
    for (int capacity : {96, 128, 192}) {
        __weak id<MTLBuffer> previous[@COUNT@] = {};
        const int old_capacity = w.pb_.C;
        @autoreleasepool {
            std::set<void*> handles;
            bool distinct = true;
            for (size_t i = 0; i < buffers.size(); ++i) {
                distinct = distinct && handles.insert(buffers[i]->handle).second;
                previous[i] = (__bridge id<MTLBuffer>)buffers[i]->handle;
            }
            if (!require(distinct, "every buffer handle is distinct")) return false;
        }  // Observer temporaries only; allocations happened before this pool.
        w.pb_.R.as<float>()[0] = 123.0f;
        const uint64_t allocations = cx.allocated();
        if (!setup(w, old_capacity) || !setup(w, old_capacity / 2)) return false;
        bool same = cx.allocated() == allocations && w.pb_.C == old_capacity &&
                    w.pb_.R.as<float>()[0] == 123.0f;
        @autoreleasepool {
            for (size_t i = 0; i < buffers.size(); ++i)
                same = same && (__bridge void*)previous[i] == buffers[i]->handle;
        }
        if (!require(same, "same/smaller request reuses every buffer and contents")) return false;

        // No caller pool here in the default test: the runtime must own its cleanup.
        if (!setup(w, capacity)) return false;
        size_t retained = 0;
        @autoreleasepool {
            for (size_t i = 0; i < buffers.size(); ++i) retained += previous[i] != nil;
        }
        std::printf("capacity %d -> %d: old buffers retained = %zu of %zu; footprint %.1f MiB\n",
                    old_capacity, capacity, retained, buffers.size(), footprint_mib());
        if (!require(retained == 0, "growth deallocates every old Metal buffer")) return false;
        if (!require(w.pb_.C == capacity && libraries ==
                     std::array<int, 3>{w.pb_.lib, w.pb_.lgdn, w.pb_.lqsa},
                     "growth preserves libraries and capacity")) return false;
        @LAYOUT_CHECK@
        bool usable = true;
        for (auto* b : buffers) usable = usable && b->handle && b->ptr && b->bytes;
        if (!require(usable, "replacement buffers remain usable")) return false;
        for (auto* b : buffers) b->as<uint32_t>()[0] = 17;
    }
    __weak id<MTLBuffer> last[@COUNT@] = {};
    @autoreleasepool {
        for (size_t i = 0; i < buffers.size(); ++i) last[i] = (__bridge id<MTLBuffer>)buffers[i]->handle;
    }
    for (auto* b : buffers) cx.free(*b);
    bool freed = true;
    @autoreleasepool {
        for (size_t i = 0; i < buffers.size(); ++i) freed = freed && last[i] == nil;
    }
    std::printf("after final free: footprint %.1f MiB\n", footprint_mib());
    return require(freed, "final workspace deallocated without a caller pool");
}

@DENSE_CHECK@
int main() {
    @autoreleasepool {
        if (MTLCreateSystemDefaultDevice() == nil) {
            std::puts("SKIP: no Metal device available");
            return 77;
        }
    }
    mtl::Context cx;
    @RUN_DENSE_CHECK@
    @RUN_PART_CHECK@
    std::printf("device: %s; no model loaded; allocation-pool diagnostic=%d\n",
                cx.device_name().c_str(), @DRAIN@);
    if (!scenario(cx, false, false, 0) || !scenario(cx, true, false, 144) ||
        !scenario(cx, false, true, 0) || !scenario(cx, true, true, 144)) return 1;
    std::puts("prompt workspace lifetime: PASS");
}
'''
    layout_check = ""
    if "bool v3e" in buffers:
        layout_check = ('if (!require(w.pb_.v3e == (k4 && type < 144), '
                        '"growth preserves expert-layout selection")) return false;')
    dense_check = r'''
bool dense_reuse(mtl::Context* cx_) {
    // Only two projections fit. The first has two concatenated matrices,
    // the second uses the same scratch descriptor and a permuted layout.
    std::map<size_t, mtl::Buffer> pc_dense_;
    size_t pc_dense_left_ = 1024;
    auto scratch = cx_->alloc(512);
    std::vector<size_t> offsets;
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t offset, uint32_t perm) {
        offsets.push_back(offset);
        out.as<uint32_t>()[offset / 4] = (uint32_t)t.offset + perm;
    };
    gguf::Tensor a, b, c, d;
    a.shape = b.shape = c.shape = d.shape = {16, 8};
    a.offset = 512; b.offset = 1024; c.offset = 1536; d.offset = 2048;
    __weak id<MTLBuffer> discarded = nil;
    auto run = [&](bool complete) {
        @WEIGHTS@
        const auto& first = weights(scratch, {&a, &b});
        if (!complete) {
            @autoreleasepool { discarded = (__bridge id<MTLBuffer>)first.handle; }
            return &first != &scratch && pc_dense_.empty() && pc_dense_left_ == 1024;
        }
        const auto& second = weights(scratch, {&c}, 4);
        const auto& uncached = weights(scratch, {&d});
        if (!pc_dense_.empty() || pc_dense_left_ != 1024 || &weights(scratch, {&a, &b}) != &first)
            return false;
        publish_dense();
        const auto& hit = weights(scratch, {&a, &b});
        return &hit == &first && &uncached == &scratch && pc_dense_left_ == 0 && pc_dense_.size() == 2 &&
               first.as<uint32_t>()[0] == 512 && first.as<uint32_t>()[64] == 1024 &&
               second.as<uint32_t>()[0] == 1540 && scratch.as<uint32_t>()[0] == 2048 &&
               offsets == std::vector<size_t>{0, 256, 0, 0};
    };
    bool ok = run(false) && pc_dense_.empty() && pc_dense_left_ == 1024;
    @autoreleasepool { ok = ok && discarded == nil; }
    offsets.clear();
    ok = ok && run(true);
    for (auto& item : pc_dense_) cx_->free(item.second);
    cx_->free(scratch);
    return require(ok, "dense prompt cache keeps fused rows and falls back to scratch");
}
'''
    expert_check = r'''
    for (bool pairs : {false, true}) {
        Window w{&cx};
        w.sx_on_ = true;
        w.layout_k4 = !pairs;
        w.lmm_ = 0;
        w.gate.type = 0;
        __weak id<MTLBuffer> xr = nil, gu = nil;
        for (int rows : {64, 193}) {
            if (!setup(w, rows)) return 1;
            auto& b = w.pb_;
            @autoreleasepool {
                if (!require(xr == nil && gu == nil, "old expert scratch released")) return 1;
                xr = (__bridge id<MTLBuffer>)b.sx_xr.handle;
                gu = (__bridge id<MTLBuffer>)b.sx_gu.handle;
            }
            const size_t entries = size_t(rows) * TOPK;
            if (!require(b.sx_xr.bytes >= 4ull * rows * N &&
                         (pairs ? b.sx_gu.bytes >= 8 * entries * NFF && b.sx_act.bytes >= 4 * entries * NFF &&
                                  b.sx_ye.bytes >= 4 * entries * N && b.sx_g.bytes >= 4 * (776 + entries) &&
                                  !b.GU.handle
                                : !b.sx_gu.handle && !b.sx_act.handle && !b.sx_ye.handle && !b.sx_g.handle &&
                                  b.GU.handle), "expert scratch matches the selected path")) return 1;
        }
        for (auto& buf : w.pb_.owned) cx.free(buf);
        @autoreleasepool {
            if (!require(xr == nil && gu == nil, "last expert scratch released")) return 1;
        }
    }
''' if "sx_xr" in names else ""
    reuse_check = r'''
            auto check_output = [&](const mtl::Buffer& out, const mtl::Buffer& storage, size_t width, size_t element = 4) {
                const size_t bytes = element * rows * width;
                const bool shared = storage.bytes >= bytes;
                return out.handle && out.bytes >= bytes && (out.handle == storage.handle) == shared;
            };
            std::set<void*> owners_seen;
            for (auto& buf : b.owned)
                if (!require(owners_seen.insert(buf.handle).second, "workspace owner is unique")) return 1;
            if (!require(check_output(b.yf, b.YE, G_GDNF) && check_output(b.qfull, b.XS, G_QFULL) &&
                         check_output(b.yg, b.XS, G_ZV) && check_output(b.gvc, b.XS, G_ZV) &&
                         check_output(b.go, b.xn, G_ZV) && check_output(b.ygh, b.xnh, G_ZV, 2) &&
                         check_output(b.qcur, b.xn, G_QOUT) && check_output(b.qcurh, b.xnh, G_QOUT, 2) &&
                         check_output(b.xqh, b.HS, G_QOUT, 2) &&
                         check_output(b.pkey, b.YE, G_HCD) && check_output(b.keyn, b.XS, G_HCD) &&
                         check_output(b.qn, b.YE, G_HCD) && check_output(b.gated, b.xn, G_HCD),
                         "serial projection outputs reuse sufficient storage")) return 1;
            if (!require(std::set<void*>{b.yf.handle, b.go.handle, b.gvc.handle, b.ygh.handle}.size() == 4 &&
                         std::set<void*>{b.qfull.handle, b.qcur.handle, b.qcurh.handle, b.xqh.handle, b.part.handle}.size() == 5,
                         "GDN and attention preserve live inputs")) return 1;
            if (!require(b.qfull.handle != b.scores.handle &&
                         std::set<void*>{b.qn.handle, b.keyn.handle, b.gated.handle, b.normW.handle}.size() == 4,
                         "simultaneous attention and PLE operands are distinct")) return 1;
''' if not args.source_ref or "auto reuse16" in setup else ""
    retry_check = r"""
        // Allow the first buffer but force the next allocation to fail.
        workspace_limit = 4096ull * HC * N * 4;
        if (!require(!setup(w, 4096) && !w.pb_.C && w.pb_.owned.empty() && !w.pb_.R.handle,
                     "failed growth releases the incomplete workspace")) return 1;
        if (!require(setup(w, 1024) && w.pb_.C == 1024 && w.pb_.R.handle,
                     "smaller workspace works after failed growth")) return 1;
        workspace_limit = SIZE_MAX;
""" if "pc_optional_bytes" in setup else ""
    part_check = r'''
    {
        Window w{&cx};
        fused_inputs = true;
        w.layout_k4 = w.fast_decode_ = w.sx_on_ = true;
        w.f_.meta_str["qwen4exp.strata_tier"] = "ultra";
        w.lmm_ = 0;   // only the allocation layout is exercised
        w.nexp_ = 256;
        w.gate.type = 0;
        __weak id<MTLBuffer> previous = nil;
        for (int rows : {64, 193}) {
            if (!setup(w, rows)) return 1;
            auto& b = w.pb_;
            @autoreleasepool {
                if (!require(previous == nil, "previous attention workspace released")) return 1;
                previous = (__bridge id<MTLBuffer>)b.part.handle;
            }
            const bool reuse = b.fast_ultra && b.mergeh;
@REUSE_CHECK@
            const size_t stride = 4ull * PC_QCHUNKS * G_QH * (G_QD + 2);
            const size_t score_stride = 4ull * (w.max_cells_ / 4 + 2);
            int owners = 0;
            for (const auto& buf : b.owned) owners += buf.handle == b.part.handle;
            if (!require(owners == 1 && b.part_rows > 0 && b.part_rows * stride <= b.part.bytes &&
                         b.part_rows * score_stride <= b.scores.bytes && 4ull * b.part_rows * PC_QB <= b.qids.bytes &&
                         (reuse ? ((b.part_rows == rows || b.part_rows % 16 == 0) && b.part.handle == b.YE.handle &&
                                   b.scores.handle == b.YE.handle && !b.XQ.handle)
                                : (b.part_rows == rows && b.part.handle != b.YE.handle && b.XQ.handle)),
                         "prompt attention workspace fits, with one owner")) return 1;
        }
@RETRY_CHECK@
        for (auto& buf : w.pb_.owned) cx.free(buf);
        fused_inputs = false;
        @autoreleasepool {
            if (!require(previous == nil, "last attention workspace released")) return 1;
        }
    }
'''
    replacements = {
        "@RUN_PART_CHECK@": expert_check + (part_check.replace("@REUSE_CHECK@", reuse_check).replace("@RETRY_CHECK@", retry_check) if "part_rows" in buffers else ""),
        "@DENSE_CHECK@": dense_check.replace("@WEIGHTS@", dense) if dense else "",
        "@RUN_DENSE_CHECK@": "if (!dense_reuse(&cx)) return 1;" if dense else "",
        "@GEOMETRY@": geometry, "@CONSTANTS@": constants,
        "@BUFFERS@": buffers, "@SETUP@": setup, "@PRELUDE@": prelude,
        "@COUNT@": str(len(names)),
        "@REFERENCES@": ", ".join("&w.pb_." + name for name in names),
        "@DRAIN@": "true" if args.drain_allocation_pools else "false",
        "@OPTIONAL_MIXR@": " ".join(
            f"if ({cond}buffer == &w.pb_.{name}) continue;"
            for name, cond in (("mixr", "!had && "), ("R2", ""), ("yf", ""), ("Wcat", ""), ("GU", ""),
                              ("sx_xr", ""), ("sx_gu", ""), ("sx_act", ""), ("sx_ye", ""), ("sx_g", ""),
                              ("gwy_U", ""), ("gwy_W", ""), ("gwy_lg", ""), ("gwy_M", ""))   # GU: only with the .strata matmul2d experts (sxmm); gwy_*: only with Q4M_GDN_WY=1 (WY chunked GDN scan), not set in this fixture
            if name in names),
        "@LAYOUT_CHECK@": layout_check,
    }
    for marker, value in replacements.items():
        harness = harness.replace(marker, value)
    args.build_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lifetime-", dir=args.build_dir) as tmp:
        source = pathlib.Path(tmp) / "prompt_workspace.mm"
        binary = pathlib.Path(tmp) / "prompt_workspace"
        source.write_text(harness, encoding="utf-8")
        subprocess.run([
            args.cxx, "-std=c++20", "-O1", "-fobjc-arc",
            *(["-I", str(args.geometry_dir)] if args.geometry_dir else []),
            "-I", str(root / "metal/src"), "-I", str(root / "include"), str(source), str(args.runtime.resolve())] + ([str(args.runtime_core.resolve())] if args.runtime_core else []) + [
            "-framework", "Metal", "-framework", "Foundation", "-o", str(binary),
        ], check=True)
        # A keep-alive command buffer can retain every tracked allocation
        # during the immediate weak-reference checks. Isolate the allocator
        # under test without draining the calling thread's autorelease pool.
        env = dict(os.environ, STRATA_METAL_KEEPALIVE_MS="0", Q4M_PF_MM="1", Q4M_PF_SG="0")
        return subprocess.run([str(binary)], env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
