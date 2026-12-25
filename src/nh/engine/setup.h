// setup.h - from the server's Settings to what this engine starts with (options out of range clamped, the environment
// switches of A B runs applied), and the memory it comes to: shared by Engine::open and Engine::plan, so the plan is
// the start's own arithmetic.
#pragma once

#include <cstdint>
#include <string>

#include "src/json/writer.h"
#include "src/nh/engine/host_tier.h"
#include "src/nh/model.h"
#include "src/server/engine_api.h"

namespace fp4::nh {

inline constexpr int kMaxContext = 262144;    // the model's trained length
// Resume points without --snapshots: an agent's turns need about four, and each slot keeps two of its own.
constexpr int snapshots_auto(int slots) { return 4 + 2 * slots; }
inline constexpr int kSnapshotsMax = 256;

struct Setup {
    ModelOptions model;
    int ctx_asked = 0;
    int snapshots = snapshots_auto(1);
    bool snapshots_by_slots = true;           // no --snapshots given
    int snap_stride = 0;                      // a resume point every this many tokens of a long read; 0: none
    double host_cache_gib = 0;
    bool copy = true;
    int copy_rows = Model::max_draft_rows();   // the most rows of a verify step (--copy-wide)
    double warm_hold_s = 0;
    std::string no_drafter;                   // why the folder of --drafter-dir is not used; empty: it is, or none given
};
Setup resolve(const Settings& st);

// --host-cache-gib in whole blocks of HostTier::kBlock positions.
int host_blocks(const Setup& s, int kv_position);

// The memory of a start by part: the model's figures and the engine's own on top. Snapshots and the host tier are
// counted full: the most the server takes.
struct Need {
    MemoryUse model;
    uint64_t context = 0;                     // what CUDA keeps for the process: context, code, graphs
    uint64_t context_pinned = 0;              // and in system RAM the GPU maps
    uint64_t snapshots = 0, host_tier = 0;
    uint64_t device() const { return model.device + context; }
    uint64_t pinned() const { return model.pinned + context_pinned + snapshots + host_tier; }
};
Need need_of(const Setup& s, const MemoryUse& m);

// The members of the plan's "need" object (the App reads the same names from every Nibbler server).
void write_need(json::Writer& w, const Need& n);

std::string options_json(const Setup& s);

}  // namespace fp4::nh
