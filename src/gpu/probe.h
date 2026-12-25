// probe.h - bound probes (docs/LEVERS.md 62, src/engine README "Bound probes"): deliberately broken forms of the
// decode round that bound what a part could ever give (weights from L2 or not loaded, products without their maths,
// kernels skipped by name). Compiled in only by a probe build (src/gpu/probe.cmake defines NIBBLER_PROBE); in any
// other build the registry stays empty, apply() refuses and nothing of it reaches a kernel. Output is garbage.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace fp4::gpu::probe {

// Modes of a kernel family (bits of the family's own __constant__ word, src/gpu/probe.cuh).
enum : unsigned {
    kL2W = 1,      // every weight load of the family (ldw, hc's bulk copies) reads a 4 MiB window instead: from L2
    kNoLoad = 2,   // ldw returns a constant without touching memory
    kNoMath = 4,   // the product loops keep their weight loads but skip the maths (decode, activation loads, mma)
    kFreeze = 8,   // moe: every row keeps the experts of the last round without a probe (garbage numbers upstream
                   // would otherwise route all rows alike and read fewer experts)
};
inline constexpr size_t kBufBytes = 4u << 20;   // the address window; the buffer is twice that, for bulk copies

// A family's setter (one per translation unit that registers, FP4_PROBE_FAMILY): mode bits, grid range
// [gmin, gmax] of the kernels it acts in (gridDim.x), the L2 buffer.
struct Family {
    const char* name;
    bool (*set)(unsigned bits, int gmin, int gmax, const void* buf);
};
inline std::vector<Family>& families() {
    static std::vector<Family> f;
    return f;
}
// Graph kernel nodes skipped by name (src/gpu/stream.cpp; null outside probe builds): the nodes whose (mangled)
// kernel name contains one of the '|'-separated parts (a part "a&b": both) run an empty kernel instead in every graph
// (it keeps the node's PDL edges: trigger, wait, end); an empty pattern restores all.
// Returns the number of nodes disabled.
inline int (*&skip_hook())(const char* patterns) {
    static int (*f)(const char*) = nullptr;
    return f;
}
inline bool built_in() { return !families().empty() || skip_hook() != nullptr; }

// spec: items separated by ',': "<family>.<mode>[+<mode>..][@gmin-gmax]" (family prod, k8, moe, hc, rows or all;
// mode l2w, noload, nomath, freeze) or "skip:<part>|<part>..". Several items may name one family: their modes add up,
// the last grid range counts. An empty spec or "off" turns everything off. Prints what it set.
inline bool apply(const std::string& spec, std::string* err) {
    if (!built_in()) {
        if (err) *err = "not a probe build (src/gpu/probe.cmake)";
        return spec.empty() || spec == "off";
    }
    // The L2 window's bytes: random in 0..63, so every format reads finite positive values (E4M3, BF16 and F16 have no
    // NaN or Inf there, and the routed experts' scale bytes stay inside their tables: a set sign bit indexes past
    // them) and the logits after a probe are not all equal: equal logits make the head's selection collect every
    // id (slower than the real round; measured with a constant fill).
    static void* buf = nullptr;
    if (!buf) {
        std::vector<unsigned char> h(2 * kBufBytes);
        uint32_t x = 0x12345678u;
        for (auto& c : h) x = x * 1664525u + 1013904223u, c = static_cast<unsigned char>((x >> 24) & 0x3Fu);
        if (cudaMalloc(&buf, h.size()) != cudaSuccess || cudaMemcpy(buf, h.data(), h.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (err) *err = "probe buffer";
            return false;
        }
    }
    struct Want {
        unsigned bits = 0;
        int gmin = 0, gmax = 1 << 30;
    };
    std::vector<Want> want(families().size());
    std::string skip;
    for (size_t p = 0; p <= spec.size();) {
        size_t q = spec.find(',', p);
        if (q == std::string::npos) q = spec.size();
        const std::string it = spec.substr(p, q - p);
        p = q + 1;
        if (it.empty() || it == "off") continue;
        if (it.starts_with("skip:")) {
            skip += (skip.empty() ? "" : "|") + it.substr(5);
            continue;
        }
        const size_t dot = it.find('.');
        if (dot == std::string::npos) {
            if (err) *err = "probe item without a mode: " + it;
            return false;
        }
        const std::string fam = it.substr(0, dot);
        std::string modes = it.substr(dot + 1);
        Want w;
        if (const size_t at = modes.find('@'); at != std::string::npos) {
            w.gmin = std::atoi(modes.c_str() + at + 1);
            const size_t dash = modes.find('-', at);
            w.gmax = dash != std::string::npos ? std::atoi(modes.c_str() + dash + 1) : w.gmax;
            modes.resize(at);
        }
        for (size_t a = 0; a <= modes.size();) {
            size_t b = modes.find('+', a);
            if (b == std::string::npos) b = modes.size();
            const std::string m = modes.substr(a, b - a);
            a = b + 1;
            if (m == "l2w") w.bits |= kL2W;
            else if (m == "noload") w.bits |= kNoLoad;
            else if (m == "nomath") w.bits |= kNoMath;
            else if (m == "freeze") w.bits |= kFreeze;
            else {
                if (err) *err = "unknown probe mode: " + m;
                return false;
            }
        }
        bool hit = false;
        for (size_t i = 0; i < families().size(); ++i)
            if (fam == "all" || fam == families()[i].name) {
                want[i].bits |= w.bits, want[i].gmin = w.gmin, want[i].gmax = w.gmax;
                hit = true;
            }
        if (!hit) {
            if (err) *err = "unknown probe family: " + fam;
            return false;
        }
    }
    for (size_t i = 0; i < families().size(); ++i)
        if (!families()[i].set(want[i].bits, want[i].gmin, want[i].gmax, buf)) {
            if (err) *err = std::string("probe setter failed: ") + families()[i].name;
            return false;
        }
    const int n = skip_hook() ? skip_hook()(skip.c_str()) : 0;
    if (n < 0 || (!skip.empty() && n == 0)) {
        if (err) *err = n < 0 ? "a skipped node could not be updated" : "skip pattern matched no graph node: " + skip;
        return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

}  // namespace fp4::gpu::probe
