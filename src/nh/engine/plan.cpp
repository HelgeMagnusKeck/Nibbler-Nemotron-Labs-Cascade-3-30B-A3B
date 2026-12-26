// plan.cpp - Engine::plan (nibbler.exe --plan): what a start with these settings takes on this machine as it is now,
// from Model::plan (the load's own arithmetic) and Windows' counters; on Linux the kernel's, and CUDA's for a GPU with
// memory of its own (device_linux.cpp). No CUDA context on Windows, no weight read. The names and
// meanings are the Mistral and Qwen servers', whose plans the Nibbler app reads with the same parser.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>

#include "src/engine/memplan.h"
#include "src/gpu/gpu.h"
#include "src/nh/dflash/dflash.h"
#include "src/nh/engine/setup.h"
#include "src/nh/machine.h"
#include "src/nh/nh.h"

namespace fp4 {

namespace nh {

namespace {
// What the process holds beyond its own allocations: the CUDA context, the kernels' code, the graphs. By Windows'
// counters on the N1X (2026-12-25, contexts of 65,536 and 262,144, with and without kv8, from the load's end to a long
// read, verify steps and all snapshots taken; README.md "The plan"): 186.6 to 189.9 MiB on the GPU, 73.9 of shared memory.
// 36 MB of that are the sampler's for the rows of a verify step (sample_rows.cu). Before it, and before rows.cu: 160.2 to
// 160.8 with the graphs of the steps of up to 64 rows, 150.0 to 154.5 with those of up to 8 alone; 67.9 to 72.2 shared.
// The graphs for 96 and 128 rows (2026-12-26): 5 more.
// For the RTX 4070 both are guesses: the N1X's figures for steps of up to 8 rows, not measured there.
constexpr uint64_t kContextBytes = (kHasCorePool ? 151ull : 193ull) << 20;
constexpr uint64_t kContextPinned = (kHasCorePool ? 70ull : 74ull) << 20;
// The graphs of the steps of several requests (batch.h, one for each row count), with --slots above 1: 13.0 MiB with 4
// slots, 14.2 with 8 and the draft model's below.
constexpr uint64_t kBatchGraphs = 14ull << 20;
// The draft model's graphs then, two for each slot and one for each count it drafts for: 6.6 and 6.9 MiB (8 and 4 slots).
constexpr uint64_t kDraftGraphs = 7ull << 20;
}  // namespace

Setup resolve(const Settings& st) {
    const auto env = [](const char* name) { return std::getenv(name) != nullptr; };
    Setup s;
    ModelOptions& o = s.model;
    o.dir = st.model_dir;
    s.ctx_asked = st.max_context;
    o.max_ctx = std::clamp(st.max_context > 0 ? st.max_context : 65536, 64, kMaxContext);
    if (const char* f = std::getenv("NIBBLER_ROUTING_STATS")) o.routing_stats = f;
    else o.routing_stats = std::filesystem::path(st.model_dir) / "routing_stats.json";
    if (std::error_code ec; !std::filesystem::exists(o.routing_stats, ec)) o.routing_stats.clear();
    if (st.prompt_chunk > 0) o.prefill_rows = st.prompt_chunk;
    o.prompt_moe4 = st.prompt_4bit;
    o.prompt_attn4 = !env("NIBBLER_NO_PROMPT_ATTN4");   // the N1X's: attention in 8 bits instead of 16
    o.route_trace = env("NIBBLER_ROUTE_TRACE");
    // The variables turn single forms off for A B runs; the options are the server's.
    o.adapt_spares = env("NIBBLER_NO_ADAPT") ? 0 : std::max(0, st.adapt_spares);
    o.lend = st.lend && !env("NIBBLER_NO_LEND");
    o.kv8 = st.kv8 != 0 && !env("NIBBLER_NO_KV8");
    o.prompt_f8 = (kPromptF8 || env("NIBBLER_PROMPT_F8")) && !env("NIBBLER_NO_PROMPT_F8");   // else their exact form
    o.prompt_pv16 = !env("NIBBLER_NO_PROMPT_PV16");   // FP32 P V sums in attention
    o.prompt_k8 = !env("NIBBLER_NO_PROMPT_K8");       // attention on decoded K
    o.prompt_f16_sums = !env("NIBBLER_NO_PROMPT_F16_SUMS");   // the matrix products' sums in f32
    if (const char* v = std::getenv("NIBBLER_PROMPT_MIN")) o.prefill_min = std::max(1, std::atoi(v));   // shorter prompts: the writing steps' arithmetic
    if (const char* v = std::getenv("NIBBLER_STREAM_FRAC")) o.prefill_stream_frac = static_cast<float>(std::atof(v));
    if (env("NIBBLER_NO_CPU_PROMPT")) {   // every cold expert streamed, as before 2026-12-22
        o.prefill_cpu_rows = 0;
        o.prefill_min = 192;
    }
    o.slots = kRowSteps ? std::clamp(st.slots, 1, kMaxSlots) : 1;
    s.snapshots_by_slots = st.snapshots < 0;
    s.snapshots = s.snapshots_by_slots ? snapshots_auto(o.slots) : std::min(st.snapshots, kSnapshotsMax);
    s.snap_stride = std::max(0, st.snap_stride);
    s.host_cache_gib = std::max(0.0, st.host_cache_gib);
    s.copy = st.copy && !env("NIBBLER_NO_SPEC");
    if (!st.drafter_dir.empty() && !env("NIBBLER_NO_SPEC")) {   // a folder without a drafter this engine knows: served without
        if (auto ok = DFlash::check(st.drafter_dir); ok) o.draft_model = st.drafter_dir;
        else s.no_drafter = ok.error().message;
    }
    // 0 and small numbers keep the steps of up to kMaxRows, which cost nothing extra.
    if (st.copy_wide >= 0) s.copy_rows = std::clamp(st.copy_wide, kMaxRows, Model::max_draft_rows());
    // The laptop's wide steps only after an exact read: after an FP8 one they got copied words wrong (LEVERS.md).
    if (!kPromptF8 && o.prompt_f8) s.copy_rows = std::min(s.copy_rows, kMaxRows);
    s.warm_hold_s = std::max(0.0, st.warm_hold_s);
    return s;
}

int host_blocks(const Setup& s, int kv_position) {
    const double block = static_cast<double>(HostTier::kBlock) * kv_position;
    return static_cast<int>(s.host_cache_gib * 1024.0 * 1024.0 * 1024.0 / block);
}

Need need_of(const Setup& s, const MemoryUse& m) {
    Need n;
    n.model = m;
    n.context = kContextBytes + (s.model.slots > 1 ? kBatchGraphs + (m.drafter > 0 ? kDraftGraphs : 0) : 0);
    n.context_pinned = kContextPinned;
    n.snapshots = static_cast<uint64_t>(s.snapshots) * StateSnapshot::bytes();
    n.host_tier = static_cast<uint64_t>(host_blocks(s, m.kv_position)) * HostTier::kBlock * static_cast<uint64_t>(m.kv_position);
    return n;
}

void write_need(json::Writer& w, const Need& n) {
    const MemoryUse& m = n.model;
    const uint64_t weights = m.dense + m.experts;
    const auto put = [&](const char* k, uint64_t v) { w.key(k).unsigned_integer(v); };
    put("device", n.device());
    put("deviceWeights", weights);
    put("deviceExperts", m.experts);   // of deviceWeights
    put("deviceStaging", 0);           // the load stages in system RAM (pinnedStaging)
    put("deviceTables", 0);
    put("deviceEngine", n.device() - weights);
    put("deviceVision", 0);
    put("deviceHeadroom", m.reserve);   // not in "device": the start leaves it free
    put("engineKvPool", m.kv);
    put("engineSlots", m.states);
    put("enginePrompt", m.prompt);
    put("engineDrafter", m.drafter);
    put("engineOther", m.work + n.context);
    put("pinned", n.pinned());
    put("pinnedTables", m.embedding + m.cold_experts + m.drafter_pinned);
    put("pinnedExperts", m.cold_experts);   // of pinnedTables: the routed experts the GPU does not hold
    put("pinnedSnapshots", n.snapshots);
    put("pinnedHostTier", n.host_tier);
    put("pinnedBuffers", m.buffers + n.context_pinned);
    put("pinnedStaging", m.staging);   // not in "pinned": held during the load only
    put("hostNgramCache", 0);
}

std::string options_json(const Setup& s) {
    std::string out(1024, '\0');
    json::Writer w(out.data(), out.size());
    w.begin_object();
    w.key("ctx").integer(s.model.max_ctx).key("kv8").boolean(s.model.kv8);
    w.key("slots").integer(s.model.slots);
    w.key("snapshots").integer(s.snapshots).key("snap-stride").integer(s.snap_stride);
    w.key("host-cache-gib").number(s.host_cache_gib).key("prompt-chunk").integer(s.model.prefill_rows).key("prompt-4bit").boolean(s.model.prompt_moe4);
    w.key("copy").boolean(s.copy).key("copy-wide").integer(s.copy_rows).key("drafter").boolean(!s.model.draft_model.empty());
    w.key("warm-hold").number(s.warm_hold_s);
    if (kHasCorePool) w.key("adapt-spares").integer(s.model.adapt_spares).key("lend").boolean(s.model.lend);
    w.end_object();
    out.resize(w.size());
    return out;
}

}  // namespace nh

std::string Engine::plan(const Settings& st, double device_before, int port) {
    using namespace nh;
    (void)device_before;   // the vision tower of the Qwen server: this model reads no pictures
    const Setup s = resolve(st);
    if (!s.no_drafter.empty()) std::fprintf(stderr, "engine: no draft model: %s\n", s.no_drafter.c_str());
    std::string err;
    // The driver first: with one older than this build's CUDA the start fails before the memory matters
    const auto driver = gpu::check_driver();
    auto machine = gpu::system_memory();
    // A nibbler server on the port would be replaced by the start: the plan is made as if it had stopped
    const std::optional<gpu::ServerProcess> running = gpu::server_on_port(port);
    if (machine && running && running->counted)
        *machine = engine::without_server(*machine, running->memory.dedicated, running->memory.shared, running->ram);
    const auto less = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    std::optional<Need> need;
    uint64_t free_gpu = 0, free_share = 0;
    if (!driver) err = driver.error().message;
    else if (!machine) err = machine.error().message;
    else {
        // What CUDA would call free once the process has its context. The N1X also lends Windows RAM to the GPU when the
        // share is full (a start goes on there, slower: see the advice below); the RTX 4070 has its own memory only.
        // Compared with a load on the N1X alone. On the RTX 4070 it is a guess that CUDA reports what the counters leave
        // (Windows may keep some back), and with it the number of experts the plan puts on the GPU (5.6 MB each).
        if (machine->own_context) machine->share_used = less(machine->share_used, need_of(s, {}).context);   // counted below
        free_share = less(machine->share, machine->share_used);
        free_gpu = free_share + (kHasCorePool ? 0 : less(machine->shared_segment, machine->shared_used));
        auto m = Model::plan(s.model, less(free_gpu, need_of(s, {}).context));
        if (!m) err = m.error().message;
        else need = need_of(s, *m);
    }
    std::string out(16384, '\0');
    json::Writer w(out.data(), out.size());
    const auto system = [&](const SystemMemory& m) {
        w.key("system").begin_object();
        w.key("gpuShare").unsigned_integer(m.share).key("gpuShareUsed").unsigned_integer(m.share_used);
        w.key("sharedGpuMemory").unsigned_integer(m.shared_segment).key("sharedGpuMemoryUsed").unsigned_integer(m.shared_used);
        w.key("ramTotal").unsigned_integer(m.ram_total).key("ramFree").unsigned_integer(m.ram_free);
        w.key("ramInstalled").unsigned_integer(m.ram_installed).key("unified").boolean(m.unified);
        if (running) {   // the figures above are as if it had stopped (counted)
            w.key("runningServer").begin_object();
            w.key("pid").unsigned_integer(running->pid).key("port").integer(port).key("counted").boolean(running->counted);
            if (running->counted) {
                w.key("device").unsigned_integer(running->memory.dedicated);
                w.key("pinned").unsigned_integer(running->memory.shared).key("ram").unsigned_integer(running->ram);
            }
            w.end_object();
        }
        w.end_object();
    };
    w.begin_object().key("format").integer(1);
    if (!need) {
        w.key("ok").boolean(false).key("error").string(err);
        if (machine) system(*machine);
    } else {
        const MemoryUse& m = need->model;
        const double gib = 1024.0 * 1024.0 * 1024.0;
        err = m.error;
        // The pinned memory: out of the free RAM, and of the part of it the GPU can map
        const uint64_t pin = need->pinned() + m.staging;
        uint64_t segment = machine->shared_segment ? less(machine->shared_segment, machine->shared_used) : ~0ull;
        if (machine->unified) segment = less(machine->ram_free, need->device());   // one pool: what the GPU's part leaves
        if (err.empty() && pin > std::min(machine->ram_free, segment))
            err = std::format("the pinned memory ({:.1f} GiB) does not fit the system RAM that is free for it ({:.1f} GiB): "
                              "close programs, or take a smaller --host-cache-gib or --snapshots",
                              static_cast<double>(pin) / gib, static_cast<double>(std::min(machine->ram_free, segment)) / gib);
        w.key("ok").boolean(err.empty()).key("error").string(err);
        system(*machine);
        w.key("need").begin_object();
        write_need(w, *need);
        w.key("freeShare").unsigned_integer(less(free_share, need->device()));
        w.end_object();
        const int blocks = host_blocks(s, m.kv_position);
        w.key("plan").begin_object();
        w.key("context").integer(s.model.max_ctx).key("contextAsked").integer(s.ctx_asked).key("slots").integer(s.model.slots);
        w.key("snapshots").integer(s.snapshots).key("snapshotsAuto").boolean(s.snapshots_by_slots);
        w.key("snapshotBytes").unsigned_integer(StateSnapshot::bytes());
        w.key("kvTokens").integer(static_cast<int64_t>(s.model.max_ctx) * s.model.slots).key("kvGib").number(static_cast<double>(m.kv) / gib);
        w.key("kvPool").boolean(false).key("kvAuto").boolean(false).key("kv8").boolean(s.model.kv8);
        w.key("promptChunk").integer(s.model.prefill_rows).key("bytesPerToken").integer(m.kv_position);
        w.key("hostCacheTokens").integer(static_cast<int64_t>(blocks) * HostTier::kBlock);
        w.key("expertsGpu").integer(m.gpu_experts).key("expertsTotal").integer(kMoeLayers * kExperts);
        std::string why;
        if (s.ctx_asked > s.model.max_ctx) why = std::format("the model reads at most {} tokens", kMaxContext);
        w.key("why").string(why).end_object();
        // The GPU share to set in the NVIDIA app: there is one on the N1X only
        engine::ShareAdvice adv{};
        std::string text;
        if (!kHasCorePool) {
            adv = engine::share_advice(*machine, static_cast<double>(m.least + need->context + m.reserve),
                                       static_cast<double>(need->pinned()));
            text = engine::share_advice_text(*machine, adv);
#ifndef _WIN32
            // Nothing to set here. Under WSL the share is Windows' and CUDA's figures do not tell it.
            if (!machine->unified) adv = {}, text.clear();
#endif
            if (text.empty() && need->device() > free_share)
#ifdef _WIN32
                text = std::format("The GPU's share of the memory has {:.1f} GiB free of the {:.1f} GiB the model needs: the "
                                   "rest would lie in Windows' RAM, which the GPU reads slower. Close programs that use "
                                   "the GPU",
                                   static_cast<double>(free_share) / gib, static_cast<double>(need->device()) / gib);
#else
                text = std::format("{:.1f} GiB of memory are free of the {:.1f} GiB the model needs on the GPU: close "
                                   "programs that hold much memory",
                                   static_cast<double>(free_share) / gib, static_cast<double>(need->device()) / gib);
#endif
        }
        w.key("advice").begin_object();
        w.key("minShareGb").integer(adv.min_gb).key("maxShareGb").integer(adv.max_gb);
        w.key("installedGib").number(adv.installed_gib).key("text").string(text);
        w.end_object();
    }
    w.end_object();
    if (!w.ok()) return R"({"format":1,"ok":false,"error":"the plan did not fit its buffer"})";
    out.resize(w.size());
    return out;
}

}  // namespace fp4
