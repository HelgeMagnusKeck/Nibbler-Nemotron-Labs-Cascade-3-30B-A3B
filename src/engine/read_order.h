// read_order.h - which waiting prompt the batch reads next (docs/LEVERS.md 55, src/engine README "Read order"):
// the one with the fewest tokens left to read after its cache match, aged by the tokens read for others while it
// waits, so a long one is never starved. Host only, no state; Batch::step calls it, tests/engine/readorder_tests checks it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace fp4::engine {

struct ReadWait {
    int64_t left = 0;      // prompt tokens it would read now (P - 1 minus the restart point the cache offers it)
    int64_t waited = 0;    // prompt tokens read for other requests since it began waiting
    uint64_t seq = 0;      // arrival order (Batch's request id): ties go to the earlier one
};

// Rank = left - waited, the smallest first, ties by arrival. Every token read for another lowers the rank of each one
// still waiting by one. The cap: once the tokens read for others reach its own left, its rank is <= 0 and no request
// that arrives later (rank = its left >= 0) goes before it; only those already waiting then (at most slots - 1) and
// shorter ones still may. A later arrival overtakes it only if its left < left - waited at its arrival. FIFO when all
// are equal. Returns the index into w (w not empty).
inline size_t pick_read(std::span<const ReadWait> w) {
    size_t best = 0;
    for (size_t i = 1; i < w.size(); ++i) {
        const int64_t a = w[i].left - w[i].waited, b = w[best].left - w[best].waited;
        if (a < b || (a == b && w[i].seq < w[best].seq)) best = i;
    }
    return best;
}

}  // namespace fp4::engine
