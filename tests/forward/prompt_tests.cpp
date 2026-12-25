// prompt_tests.cpp - the M3 closing tests of the prompt path (design A16, section 15 M3):
//
//   forward_tests prompt identity [short|long]   a prompt read through the chunk path (Core::prompt: chunks of up to
//                    4,096 rows, every chunk bucket) leaves the same state as reading it in 32-row windows (proven equal
//                    to single rows in M2): fingerprints (GDN S + conv history, TAIL, KV cells and group keys, PLE ring
//                    rows, last ids, DFlash 2 ring cells) bit-identical, and the 6 decode steps that follow give the same
//                    logits bits and states. Prompts of 1, 100, 2,051, 4,096 tokens (short) and 11,738 (long: raw/14),
//                    each read in one call and split at an odd position (chunk boundaries inside a 4-token group).
//                    With prompt_k8 (default with dense_w4; NIBBLER_PROMPT_K8=0: off) the K8 chunk reads are compared
//                    with the chunk path in 64-token K8 calls (chunks K8, windows NVFP4 are not the same bits by
//                    design), and the NVFP4 chunk reads of prompt_k8_min (reads shorter than it; every split whose
//                    calls fit its graphs) with the windows, bit for bit; a read shorter than prompt_k8_min by default
//                    (no form given) must be one of them.
//   forward_tests prompt qfuse [n ...]   prompt_qfuse (the GDN scan and the attention writing out_proj's / o_proj's
//                    int8 group rows themselves, docs/LEVERS.md 26) against the quantization passes: K8 reads of 4,096,
//                    8,192 and 11,738 tokens (default), each in one call and split (37 + rest: a 64-row chunk with
//                    the ungated out_proj; rest + 37), in two engines with the passes and one with prompt_qfuse, one
//                    after the other in one process: the states, the 6 decode steps' logits and the states after them
//                    must be the same in all three (the second and third engine also check that a start leaves
//                    nothing unfinished behind it: src/engine README "Weights written behind the engine's back").
//   forward_tests prompt speed [n ...]   prompt tok/s of the chunk path at 2K, 4K, 8K and 11.7K tokens (raw/14), median of 3;
//                    longer n repeat raw/14 (prompt + output) and size the context for them (32K, 128K reads);
//                    chunk=N: the largest prompt chunk (CoreOptions::prompt_chunk, e.g. 16384; default 8192).
//                    ab=hc2: the engine is opened four times in this one process, prompt_hc2 off, on, on, off, and
//                    each length is read reps times per opening (default 2): the A B B A of one GPU session that
//                    separate runs cannot give while other jobs heat the GPU between them. ab=qfuse: the same with
//                    prompt_qfuse (the scan / attention writing out_proj's / o_proj's int8 rows) off, on, on, off.
//                    ab2=qfuse: both engines open at once, the reads alternating off on on off (reps rounds, default 4).
//   forward_tests prompt switches [n ...]   the server's switches for the kernel forms of 2026-12-21 (--no-k8-tma,
//                    --no-qfuse, --no-pick-parts; docs/LEVERS.md 23, 26, 32): an
//                    engine in the server's prompt set with every form on, then one per switch with its form off; each
//                    must have the form in effect as asked and read K8 prompts of 4,096 and 8,192 tokens (default; one
//                    call and 37 + rest) to the same states, 6 decode steps' logits and states after.
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/kern/hc/hc.h"
#include "src/kern/prod/k8.h"
#include "src/kern/qsa/qsa.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr int kSteps = 6;   // decode steps compared after each prompt

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} ids {},{} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.prev1,
                       f.prev2, f.gdn, f.tail, f.kv, f.ring, f.draft);
}

struct Expect {
    int n = 0;
    engine::Fingerprint fp;                   // after the prompt
    uint64_t logit[kSteps]{};                 // the steps after it
    engine::Fingerprint fp_after;
};

#define CHECKED(call)                                          \
    if (!(call)) {                                             \
        std::printf("ERROR: %s\n", err.c_str());               \
        return false;                                          \
    }

// Six single-row steps of seq[n ..] with logits: their logits hashes and the state after them.
bool steps(engine::Core& core, int slot, const std::vector<int32_t>& seq, int n, uint64_t* logit, engine::Fingerprint* after) {
    std::string err;
    for (int j = 0; j < kSteps; ++j) {
        engine::StepResult r;
        CHECKED(core.step(slot, seq[static_cast<size_t>(n + j)], true, &r, &err));
        CHECKED(core.logits_hash(0, &logit[j], &err));
    }
    CHECKED(core.fingerprint(slot, after, &err));
    return true;
}

// The reference: slot 1 reads seq in 32-row prompt windows; at every n of `ns` the fingerprint, the 6 steps and the
// state after them are recorded, then the state at n is put back and the windows go on. With prompt_k8 (the prompt
// chunks run K8 where the windows run NVFP4: not the same bits by design, src/engine README "prompt_k8") the reference
// reads through the chunk path in calls of 64 tokens instead (the smallest bucket, K8 as 32-row slices; the checked
// reads use the int8 tiles of the larger buckets): prompt chunks of every size must agree with each other.
bool reference(engine::Core& core, const std::vector<int32_t>& seq, const std::vector<int>& ns, std::vector<Expect>& out,
               bool k8) {
    std::string err;
    const int slot = 1;
    CHECKED(core.reset(slot, &err));
    int pos = 0;
    engine::WindowOut wo[1];
    for (int n : ns) {
        while (pos < n) {
            if (k8) {   // 64-token calls of the K8 form
                const int c = std::min(64, n - pos);
                CHECKED(core.prompt(slot, std::span<const int32_t>(seq.data() + pos, static_cast<size_t>(c)), nullptr, &err, 0));
                pos += c;
                continue;
            }
            const int w = std::min(engine::kMaxWindow, n - pos);
            const engine::WindowIn wi{slot, std::span<const int32_t>(seq.data() + pos, static_cast<size_t>(w))};
            CHECKED(core.window(std::span(&wi, 1), engine::Mode::prompt, wo, &err));
            pos += w;
        }
        Expect e;
        e.n = n;
        CHECKED(core.fingerprint(slot, &e.fp, &err));
        CHECKED(core.save_state(slot, &err));
        if (!steps(core, slot, seq, n, e.logit, &e.fp_after)) return false;
        CHECKED(core.restore_state(slot, &err));
        out.push_back(e);
    }
    return true;
}

// Slot 0 reads seq[0 .. n) through the chunk path in calls of the given sizes; compared with the reference.
// nv4: the form of the calls (Core::prompt; -1 by length), form: its name in the output.
bool check_chunked(engine::Core& core, Checks& ck, const std::vector<int32_t>& seq, const Expect& e,
                   const std::vector<int>& calls, double* read_s, int nv4 = -1, const char* form = "") {
    std::string err;
    const int slot = 0;
    CHECKED(core.reset(slot, &err));
    int pos = 0;
    const auto t = Clock::now();
    for (int c : calls) {
        CHECKED(core.prompt(slot, std::span<const int32_t>(seq.data() + pos, static_cast<size_t>(c)), nullptr, &err, nv4));
        pos += c;
    }
    *read_s = secs(t);
    std::string split;
    for (int c : calls) split += std::format("{}{}", split.empty() ? "" : " + ", c);
    split += form;
    engine::Fingerprint f;
    CHECKED(core.fingerprint(slot, &f, &err));
    const bool state_ok = f == e.fp;
    ck.expect(state_ok, "prompt %d (%s): state after the chunked read differs from the window read", e.n, split.c_str());
    if (!state_ok) std::printf("    got  %s\n    want %s\n", fp_str(f).c_str(), fp_str(e.fp).c_str());
    uint64_t logit[kSteps];
    engine::Fingerprint after;
    if (!steps(core, slot, seq, e.n, logit, &after)) return false;
    int bad = 0;
    for (int j = 0; j < kSteps; ++j) bad += logit[j] != e.logit[j];
    ck.expect(bad == 0, "prompt %d (%s): %d of %d following decode steps give other logits", e.n, split.c_str(), bad, kSteps);
    ck.expect(after == e.fp_after, "prompt %d (%s): state after the decode steps differs", e.n, split.c_str());
    std::printf("  %6d tokens as %-22s state %s, %d decode steps %s, state after %s (read %.1f ms, %.0f tok/s)\n", e.n,
                split.c_str(), state_ok ? "equal" : "DIFFERS", kSteps, bad ? "DIFFER" : "equal",
                after == e.fp_after ? "equal" : "DIFFERS", *read_s * 1000, e.n / *read_s);
    return true;
}

std::unique_ptr<engine::Core> open_prompt_core(bool hooks, int max_context = 12288, int chunk = 0, int hc2 = -1,
                                               int qfuse = -1, bool ngram_ssd = false) {
    engine::CoreOptions o;
    o.ngram_ssd = ngram_ssd;   // ab2=qfuse: two engines at once do not fit two pinned 19 GiB n-gram tables
    if (chunk > 0) o.prompt_chunk = chunk;
    o.prompt_hc2 = hc2;   // -1: NIBBLER_PROMPT_HC2 decides
    o.prompt_qfuse = qfuse;   // -1: NIBBLER_QFUSE decides
    o.slots = 2;
    o.max_context = max_context;
    // 21,760 B per token; the speed test reads one slot at a time (reset before each read)
    o.kv_gib = std::max(1.25, (max_context + 4096.0) * 21760.0 / (1024.0 * 1024 * 1024) + 0.5);
    o.test_hooks = hooks;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (core) std::printf("precision: %s\n", engine::stage_name(core->stage2()).c_str());
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else std::printf("engine ready in %.2f s (load %.2f s), prompt chunks up to %d rows\n", secs(t), core->load_seconds(),
                     core->prompt_chunk());
    return core;
}

bool load_doc(std::vector<int32_t>& seq, int* prompt_n) {
    Golden doc;
    if (!load_golden("raw/14_document_12000", doc)) {
        std::printf("ERROR: cannot read raw/14_document_12000\n");
        return false;
    }
    seq = doc.prompt;
    *prompt_n = static_cast<int>(doc.prompt.size());
    seq.insert(seq.end(), doc.output.begin(), doc.output.end());
    return true;
}

}  // namespace

int run_prompt(std::vector<std::string> args) {
    const std::string what = args.empty() ? "identity" : args[0];
    std::vector<int32_t> seq;
    int doc_n = 0;   // raw/14's prompt: 11,738 tokens
    if (!load_doc(seq, &doc_n)) return 1;
    if (what == "identity") {
        std::vector<std::string> parts(args.begin() + 1, args.end());
        if (parts.empty()) parts = {"short", "long"};
        std::vector<int> ns;
        for (const std::string& p : parts) {
            if (p == "short") ns.insert(ns.end(), {1, 100, 2051, 4096});
            else if (p == "long") ns.push_back(doc_n);
            else {
                std::printf("unknown part %s (short, long)\n", p.c_str());
                return 2;
            }
        }
        std::sort(ns.begin(), ns.end());
        auto core = open_prompt_core(true);
        if (!core) return 1;
        Checks ck;
        const bool k8 = core->prompt_k8();
        // prompt_k8_min: the largest call the NVFP4 chunk graphs take (the smallest captured bucket >= k8_min - 1)
        const int k8_min = core->prompt_k8_min();
        int nv4_max = 0;
        for (int b = 0; k8 && k8_min > 0 && b < engine::kChunkBucketCount && engine::kChunkBuckets[b] <= core->prompt_chunk(); ++b) {
            nv4_max = engine::kChunkBuckets[b];
            if (engine::kChunkBuckets[b] >= k8_min - 1) break;
        }
        std::vector<Expect> ex, ex8;   // the windows' states; with prompt_k8 also those of 64-token K8 calls
        const auto t0 = Clock::now();
        std::vector<int> nsw;   // the windows' reference: every n without prompt_k8, else the n an NVFP4 read checks
        for (int n : ns)
            if (!k8 || n <= nv4_max) nsw.push_back(n);
        if (!nsw.empty() && !reference(*core, seq, nsw, ex, false)) return 1;
        if (k8 && !reference(*core, seq, ns, ex8, true)) return 1;
        const std::string ref = k8 ? std::format("64-token K8 prompt chunks, and in 32-row windows up to {} tokens (the NVFP4 "
                                                 "chunks of reads shorter than prompt_k8_min {})", nv4_max, k8_min)
                                   : std::string("32-row windows");
        std::printf("reference: raw/14 read in %s up to %d tokens, %d decode steps after each of %zu points (%.1f s)\n",
                    ref.c_str(), ns.back(), kSteps, ns.size(), secs(t0));
        auto splits_of = [](int n) {
            std::vector<std::vector<int>> splits = {{n}};
            if (n == 100) splits.push_back({37, 63});
            if (n == 2051) splits.push_back({1000, 1051});
            if (n == 4096) splits.push_back({37, 4059});
            if (n > 4096) splits.push_back({37, n - 37});
            return splits;
        };
        double s = 0;
        if (!k8)
            for (const Expect& e : ex)
                for (const auto& sp : splits_of(e.n))
                    if (!check_chunked(*core, ck, seq, e, sp, &s)) return 1;
        if (k8) {
            for (const Expect& e : ex8)
                for (const auto& sp : splits_of(e.n))
                    if (!check_chunked(*core, ck, seq, e, sp, &s, 0, "  K8")) return 1;
            for (const Expect& e : ex) {
                for (const auto& sp : splits_of(e.n))
                    if (*std::max_element(sp.begin(), sp.end()) <= nv4_max && !check_chunked(*core, ck, seq, e, sp, &s, 1, "  NVFP4"))
                        return 1;
                if (e.n < k8_min && !check_chunked(*core, ck, seq, e, {e.n}, &s, -1, "  by length"))   // the default form
                    return 1;
            }
        }
        std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
        return ck.failed ? 1 : 0;
    }
    if (what == "qfuse") {
        std::vector<int> ns;
        for (size_t i = 1; i < args.size(); ++i) ns.push_back(std::max(1, std::atoi(args[i].c_str())));
        if (ns.empty()) ns = {4096, 8192, doc_n};
        const int longest = *std::max_element(ns.begin(), ns.end()) + kSteps;
        if (longest > static_cast<int>(seq.size())) {   // repeat raw/14 (prompt + output), as prompt speed does
            const std::vector<int32_t> one(seq);
            while (static_cast<int>(seq.size()) < longest) seq.insert(seq.end(), one.begin(), one.end());
        }
        const int ctx = std::max(12288, (longest + 255) / 256 * 256 + 256);
        // prompt_gdnc makes a read depend on its cuts (src/engine README), so every split is its own reference
        std::vector<std::vector<int>> calls;
        for (int n : ns)
            for (const std::vector<int>& sp : {std::vector<int>{n}, {37, n - 37}, {n - 37, 37}}) calls.push_back(sp);
        std::string err;
        // One engine's results: every split read in K8 calls, its fingerprint, the 6 decode steps and the state after.
        auto run = [&](int qf, std::vector<Expect>& out) -> bool {
            auto core = open_prompt_core(true, ctx, 0, -1, qf);
            if (!core) return false;
            if (core->prompt_qfuse() != (qf != 0)) return std::printf("ERROR: prompt_qfuse %d is not in effect\n", qf), false;
            for (const auto& sp : calls) {
                Expect e;
                e.n = 0;
                if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
                for (int c : sp) {
                    if (!core->prompt(0, std::span<const int32_t>(seq.data() + e.n, static_cast<size_t>(c)), nullptr, &err, 0))
                        return std::printf("ERROR: %s\n", err.c_str()), false;
                    e.n += c;
                }
                if (!core->fingerprint(0, &e.fp, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
                if (!steps(*core, 0, seq, e.n, e.logit, &e.fp_after)) return false;
                out.push_back(e);
            }
            return true;
        };
        // Two engines with the passes, then one with prompt_qfuse: all three the same bits. (Until 2026-12-21 the
        // second and third engine read their first prompts with the last converted matrix's scales not yet written:
        // other KV / TAIL of layer 39, other logits; src/engine README "Weights written behind the engine's back".)
        std::vector<Expect> p1, p2, q;
        if (!run(0, p1) || !run(0, p2) || !run(1, q)) return 1;
        auto same = [](const Expect& x, const Expect& y) {
            return x.fp == y.fp && x.fp_after == y.fp_after && std::equal(std::begin(x.logit), std::end(x.logit), std::begin(y.logit));
        };
        auto core_same = [](const Expect& x, const Expect& y) {
            return x.fp.gdn == y.fp.gdn && x.fp.ring == y.fp.ring && x.fp.draft == y.fp.draft && x.fp.pos == y.fp.pos;
        };
        Checks ck;
        int ctl_differ = 0;
        for (size_t i = 0; i < calls.size(); ++i) {
            std::string split;
            for (int c : calls[i]) split += std::format("{}{}", split.empty() ? "" : " + ", c);
            const bool c12 = same(p1[i], p2[i]), q1 = same(q[i], p1[i]), q2 = same(q[i], p2[i]);
            ctl_differ += !c12;
            ck.expect(core_same(q[i], p1[i]) && core_same(q[i], p2[i]), "prompt %d (%s): GDN state or rings differ",
                      p1[i].n, split.c_str());
            ck.expect(c12, "prompt %d (%s): the two pass engines differ", p1[i].n, split.c_str());
            ck.expect(q1 && q2, "prompt %d (%s): prompt_qfuse differs from the pass engines", p1[i].n, split.c_str());
            std::printf("  %6d tokens as %-14s passes 1 == 2: %-3s  qfuse == passes 1: %-3s  == passes 2: %s\n", p1[i].n,
                        split.c_str(), c12 ? "yes" : "NO", q1 ? "yes" : "no", q2 ? "yes" : "no");
        }
        std::printf("the two pass engines differed in %d of %zu reads\n", ctl_differ, calls.size());
        std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
        return ck.failed ? 1 : 0;
    }
    if (what == "switches") {
        // The server's switches for the kernel forms of 2026-12-21 (--no-k8-tma, --no-qfuse, --no-pick-parts): an
        // engine in the server's prompt set (kv8, r16, hc2, gdnc, a16, k4x2) with every form on,
        // then one engine per switch with that form off. Each must have its form in effect as asked and read the same
        // K8 prompts to the same bits (states, 6 decode steps, states after).
        std::vector<int> ns;
        for (size_t i = 1; i < args.size(); ++i) ns.push_back(std::max(1, std::atoi(args[i].c_str())));
        if (ns.empty()) ns = {4096, 8192};
        const int longest = *std::max_element(ns.begin(), ns.end()) + kSteps;
        const int ctx = std::max(12288, (longest + 255) / 256 * 256 + 256);
        std::vector<std::vector<int>> calls;
        for (int n : ns)
            for (const std::vector<int>& sp : {std::vector<int>{n}, {37, n - 37}}) calls.push_back(sp);
        struct Switch {
            const char* name;
            int k8_tma, qfuse, pick_parts;
        };
        const Switch cases[] = {
            {"all on", 1, 1, 1}, {"--no-k8-tma", 0, 1, 1}, {"--no-qfuse", 1, 0, 1}, {"--no-pick-parts", 1, 1, 0}};
        std::string err;
        Checks ck;
        std::vector<Expect> ref;
        for (const Switch& sw : cases) {
            engine::CoreOptions o;
            o.slots = 2;
            o.max_context = ctx;
            o.kv_gib = std::max(1.25, (ctx + 4096.0) * 21760.0 / (1024.0 * 1024 * 1024) + 0.5);
            o.test_hooks = true;
            o.verbose = false;
            o.stage2 = static_cast<int>(engine::serve_stage2() | engine::kStageKv8);
            o.prompt_r16 = o.prompt_hc2 = o.prompt_gdnc = o.prompt_a16 = o.prompt_k4x2 = 1;
            o.prompt_qfuse = sw.qfuse;
            o.k8_tma = sw.k8_tma;
            o.pick_parts = sw.pick_parts;
            engine::Core::pin_launch_thread();
            const auto t = Clock::now();
            auto core = engine::Core::open(o, &err);
            if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const bool tma = kern::prod8g_tma_enabled();
            const int pp = qsa::pick_parts_now();
            std::printf("%-16s engine ready in %.2f s: k8 tma %d, qfuse %d, hc2 level %d, pick parts %d (-1: policy)\n", sw.name,
                        secs(t), tma, core->prompt_qfuse(), core->prompt_hc2(), pp);
            ck.expect(core->prompt_k8() && (core->stage2() & engine::kStageKv8), "%s: the K8 prompt chunks on kv8 pages", sw.name);
            ck.expect(tma == (sw.k8_tma != 0), "%s: K8 TMA tiles %s", sw.name, sw.k8_tma ? "on" : "off");
            ck.expect(core->prompt_qfuse() == (sw.qfuse != 0), "%s: prompt_qfuse %s", sw.name, sw.qfuse ? "on" : "off");
            ck.expect(core->prompt_hc2() == hc::kHc2Level, "%s: hc2 level %d", sw.name, hc::kHc2Level);
            ck.expect(pp == (sw.pick_parts ? -1 : 0), "%s: pick partitions %s", sw.name, sw.pick_parts ? "by policy" : "off");
            for (size_t i = 0; i < calls.size(); ++i) {
                Expect e;
                if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                for (int c : calls[i]) {
                    if (!core->prompt(0, std::span<const int32_t>(seq.data() + e.n, static_cast<size_t>(c)), nullptr, &err, 0))
                        return std::printf("ERROR: %s\n", err.c_str()), 1;
                    e.n += c;
                }
                if (!core->fingerprint(0, &e.fp, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                if (!steps(*core, 0, seq, e.n, e.logit, &e.fp_after)) return 1;
                std::string split;
                for (int c : calls[i]) split += std::format("{}{}", split.empty() ? "" : " + ", c);
                if (&sw == cases) {
                    ref.push_back(e);
                    continue;
                }
                const Expect& r = ref[i];
                const bool same = e.fp == r.fp && e.fp_after == r.fp_after &&
                                  std::equal(std::begin(e.logit), std::end(e.logit), std::begin(r.logit));
                ck.expect(same, "%s: prompt %d (%s) differs from all on", sw.name, e.n, split.c_str());
                std::printf("  %6d tokens as %-12s == all on: %s\n", e.n, split.c_str(), same ? "yes" : "NO");
                if (!same) std::printf("    got  %s\n    want %s\n", fp_str(e.fp).c_str(), fp_str(r.fp).c_str());
            }
        }
        // the switches are process-wide: back to the variables' choice for whatever runs next in this process
        kern::prod8g_tma_select(-1);
        qsa::set_pick_parts(-2);
        std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
        return ck.failed ? 1 : 0;
    }
    if (what == "speed") {
        // Above raw/14's 11,738 prompt tokens the text repeats (prompt + output, again and again), so 32K and 128K
        // reads can be measured; the context is sized for the longest read.
        std::vector<int> ns;
        int reps = 3;   // reps=N: reads per length (median)
        int chunk = 0;  // chunk=N: CoreOptions::prompt_chunk
        int ab_rounds = 1;   // abx=N: the off on on off openings N times (N A B B A groups in one process)
        bool ab_hc2 = false, ab_qfuse = false, ab2_qfuse = false, reps_given = false;   // ab=hc2 / ab=qfuse: off, on, on, off in one process
        for (size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "ab=hc2") ab_hc2 = true;
            else if (args[i] == "ab=qfuse") ab_qfuse = true;
            else if (args[i] == "ab2=qfuse") ab2_qfuse = true;
            else if (args[i].starts_with("reps=")) reps = std::max(1, std::atoi(args[i].c_str() + 5)), reps_given = true;
            else if (args[i].starts_with("chunk=")) chunk = std::atoi(args[i].c_str() + 6);
            else if (args[i].starts_with("abx=")) ab_rounds = std::max(1, std::atoi(args[i].c_str() + 4));
            else ns.push_back(std::max(1, std::atoi(args[i].c_str())));
        }
        if (ns.empty()) ns = {64, 256, 1024, 2048, 4096, 8192, doc_n};
        const int longest = *std::max_element(ns.begin(), ns.end());
        if (longest > static_cast<int>(seq.size())) {
            const std::vector<int32_t> one(seq);
            while (static_cast<int>(seq.size()) < longest) seq.insert(seq.end(), one.begin(), one.end());
        }
        const int ctx = std::max(12288, (longest + 255) / 256 * 256 + 256);
        if (ab2_qfuse) {
            // Both engines open at once (two copies of the weights: a test only) and the reads alternate between them,
            // off on on off per length and round, so both see the same clocks; reps rounds (default 4).
            if (!reps_given) reps = 4;
            // (both with the n-gram table on the SSD: two pinned 19 GiB tables do not fit)
            auto off = open_prompt_core(false, ctx, chunk, -1, 0, true);
            if (!off) return 1;
            auto on = open_prompt_core(false, ctx, chunk, -1, 1, true);
            if (!on) return 1;
            if (off->prompt_qfuse() || !on->prompt_qfuse()) return std::printf("ERROR: prompt_qfuse is not in effect as asked\n"), 1;
            std::string err;
            auto read = [&](engine::Core& c, int n) -> double {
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
                    std::printf("  %6d tokens round %d: off %.0f / on %.0f / on %.0f / off %.0f tok/s  (%+.1f %%)\n", n, r, n / t[0],
                                n / t[1], n / t[2], n / t[3], (a / b - 1) * 100);
                }
                std::sort(ratio.begin(), ratio.end());
                std::printf("RESULT prompt_qfuse on / off  %6d tokens: %.0f / %.0f tok/s (%+.1f %%; median of the rounds %+.1f %%, range "
                            "%+.1f .. %+.1f %%)\n",
                            n, 2.0 * reps * n / t_on, 2.0 * reps * n / t_off, (t_off / t_on - 1) * 100, ratio[ratio.size() / 2] * 100,
                            ratio.front() * 100, ratio.back() * 100);
            }
            std::printf("RESULT PASS\n");
            return 0;
        }
        if (ab_hc2 || ab_qfuse) {
            const char* what_ab = ab_hc2 ? "prompt_hc2" : "prompt_qfuse";
            if (!reps_given) reps = 2;
            std::vector<std::vector<double>> best(2, std::vector<double>(ns.size(), 1e30)), sum(2, std::vector<double>(ns.size(), 0.0));
            std::string err;
            std::vector<int> order;
            for (int g = 0; g < ab_rounds; ++g) order.insert(order.end(), {0, 1, 1, 0});
            for (const int on : order) {
                auto core = ab_hc2 ? open_prompt_core(false, ctx, chunk, on) : open_prompt_core(false, ctx, chunk, -1, on);
                if (!core) return 1;
                if (ab_hc2 && (core->prompt_hc2() != 0) != (on != 0))
                    return std::printf("ERROR: prompt_hc2 %d is not in effect (it needs prompt_r16 and the K8 prompt chunks)\n", on), 1;
                if (ab_qfuse && core->prompt_qfuse() != (on != 0))
                    return std::printf("ERROR: prompt_qfuse %d is not in effect (it needs dense_a8 with groups)\n", on), 1;
                for (size_t k = 0; k < ns.size(); ++k) {
                    double t_best = 1e30;
                    for (int r = 0; r < reps + 1; ++r) {   // the first read of an opening is not counted (graphs, pages)
                        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                        const auto t0 = Clock::now();
                        if (!core->prompt(0, std::span<const int32_t>(seq.data(), static_cast<size_t>(ns[k])), nullptr, &err))
                            return std::printf("ERROR: %s\n", err.c_str()), 1;
                        if (r) t_best = std::min(t_best, secs(t0));
                    }
                    std::printf("  %s %s  %6d tokens: %8.1f ms  %7.0f tok/s (best of %d)\n", what_ab, on ? "on " : "off",
                                ns[k], t_best * 1000, ns[k] / t_best, reps);
                    best[on][k] = std::min(best[on][k], t_best), sum[on][k] += t_best;
                }
            }
            for (size_t k = 0; k < ns.size(); ++k)
                std::printf("RESULT %s %s  %6d tokens: mean of the openings %.0f / %.0f tok/s (%+.1f %%), %.1f -> %.1f us "
                            "per token; best %.0f / %.0f tok/s (%+.1f %%)\n",
                            what_ab, "on / off", ns[k],
                            2.0 * ab_rounds * ns[k] / sum[1][k], 2.0 * ab_rounds * ns[k] / sum[0][k],
                            (sum[0][k] / sum[1][k] - 1) * 100, sum[0][k] / (2.0 * ab_rounds) / ns[k] * 1e6,
                            sum[1][k] / (2.0 * ab_rounds) / ns[k] * 1e6, ns[k] / best[1][k], ns[k] / best[0][k],
                            (best[0][k] / best[1][k] - 1) * 100);
            std::printf("RESULT PASS\n");
            return 0;
        }
        auto core = open_prompt_core(false, ctx, chunk);
        if (!core) return 1;
        std::string err;
        auto timed = [&](int n, int reps) -> double {
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                if (!core->reset(0, &err)) return -1;
                const auto t0 = Clock::now();
                if (!core->prompt(0, std::span<const int32_t>(seq.data(), static_cast<size_t>(n)), nullptr, &err)) return -1;
                t.push_back(secs(t0));
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        std::printf("prompt read through the chunk path (raw/14 from position 0; reset before each read; median of %d; "
                    "includes the DFlash 2 ring commit of the last 2,047 positions):\n", reps);
        for (int n : ns) {
            const double s = timed(n, reps);
            if (s < 0) return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::printf("  %6d tokens: %8.1f ms  %7.0f tok/s\n", n, s * 1000, n / s);
        }
        std::printf("RESULT PASS\n");
        return 0;
    }
    std::printf("usage: forward_tests prompt identity [short|long] | prompt qfuse [n ..] | prompt switches [n ..] | prompt speed [n ..] [reps=N] [chunk=N] [ab=hc2|ab=qfuse|ab2=qfuse] [abx=N]\n");
    return 2;
}
