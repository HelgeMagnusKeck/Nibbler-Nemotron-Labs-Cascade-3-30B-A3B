// k8tma_reads - lever 23's end-to-end number: prompt reads with the dense W8A8 products on today's tiles (shape 4)
// against the TMA tiles (shape 6), two engines open at once (a test only: two copies of the weights) and the reads
// alternating off on on off per length and round, so both see the same clocks and heat.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/kern/prod/k8.h"
#include "tests/forward/common.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::unique_ptr<engine::Core> open_core(int max_context, int tma) {
    kern::prod8g_tma_select(tma);   // the shape every graph captured during the opening and the first read takes
    engine::CoreOptions o;
    o.slots = 2;
    o.max_context = max_context;
    o.kv_gib = std::max(1.25, (max_context + 4096.0) * 21760.0 / (1024.0 * 1024 * 1024) + 0.5);
    o.ngram_ssd = true;   // two pinned n-gram tables do not fit beside two copies of the weights
    o.verbose = false;
    // the server's defaults (engine.cpp core_options): the served groups with kv8, the gated prompt options on
    // (without NIBBLER_STAGE2 a Core runs the head alone, and no product reaches the W8A8 tiles)
    if (!std::getenv("NIBBLER_STAGE2")) o.stage2 = static_cast<int>(engine::serve_stage2() | engine::kStageKv8);
    o.prompt_r16 = o.prompt_hc2 = o.prompt_gdnc = o.prompt_a16 = 1;
    o.wide = 128;
    o.qsa_key16 = 1;
    std::string err;
    auto core = engine::Core::open(o, &err);
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else std::printf("engine %s ready, precision %s, prompt_k8 %d, chunks up to %d rows\n", tma ? "TMA  " : "today",
                     engine::stage_name(core->stage2()).c_str(), core->prompt_k8() ? 1 : 0, core->prompt_chunk());
    return core;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the rounds show while the run goes on (gpu.ps1 pipes the output)
    std::vector<int> ns;
    int reps = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.starts_with("reps=")) reps = std::max(1, std::atoi(a.c_str() + 5));
        else ns.push_back(std::max(1, std::atoi(a.c_str())));
    }
    if (ns.empty()) ns = {8192, 32768};
    ftest::Golden doc;
    if (!ftest::load_golden("raw/14_document_12000", doc)) return std::printf("ERROR: cannot read raw/14_document_12000\n"), 1;
    std::vector<int32_t> seq = doc.prompt;
    seq.insert(seq.end(), doc.output.begin(), doc.output.end());
    const int longest = *std::max_element(ns.begin(), ns.end());
    const std::vector<int32_t> one(seq);
    while (static_cast<int>(seq.size()) < longest) seq.insert(seq.end(), one.begin(), one.end());
    const int ctx = std::max(12288, (longest + 255) / 256 * 256 + 256);

    engine::Core::pin_launch_thread();
    auto off = open_core(ctx, 0);
    if (!off) return 1;
    auto on = open_core(ctx, 1);
    if (!on) return 1;
    std::string err;
    auto read = [&](engine::Core& c, int n) -> double {
        kern::prod8g_tma_select(&c == on.get());   // calls outside a graph follow the engine being read
        if (!c.reset(0, &err)) return -1;
        const auto t0 = Clock::now();
        if (!c.prompt(0, std::span<const int32_t>(seq.data(), static_cast<size_t>(n)), nullptr, &err)) return -1;
        return secs(t0);
    };
    for (int n : ns) {
        if (read(*off, n) < 0 || read(*on, n) < 0) return std::printf("ERROR: %s\n", err.c_str()), 1;   // graphs, pages
        std::vector<double> ratio;
        double t_off = 0, t_on = 0;
        for (int r = 0; r < reps; ++r) {
            double t[4];
            engine::Core* order[4] = {off.get(), on.get(), on.get(), off.get()};
            for (int i = 0; i < 4; ++i)
                if ((t[i] = read(*order[i], n)) < 0) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const double a = t[0] + t[3], b = t[1] + t[2];
            t_off += a, t_on += b;
            ratio.push_back(a / b - 1);
            std::printf("  %6d tokens round %d: today %.0f / TMA %.0f / TMA %.0f / today %.0f tok/s  (%+.1f %%)\n", n, r, n / t[0],
                        n / t[1], n / t[2], n / t[3], (a / b - 1) * 100);
        }
        std::sort(ratio.begin(), ratio.end());
        std::printf("RESULT TMA / today  %6d tokens: %.0f / %.0f tok/s (%+.1f %%; median of the rounds %+.1f %%, range %+.1f .. %+.1f %%)\n",
                    n, 2.0 * reps * n / t_on, 2.0 * reps * n / t_off, (t_off / t_on - 1) * 100, ratio[ratio.size() / 2] * 100,
                    ratio.front() * 100, ratio.back() * 100);
    }
    kern::prod8g_tma_select(-1);
    std::printf("RESULT PASS\n");
    return 0;
}
