// warm.h - keeps the laptop's GPU at full clocks in the pauses between requests. About 1.8 s after its last work the
// driver drops the GPU to P5 (PCIe gen 2, memory 810 MHz) and later to P8 (gen 1, 405 MHz); the next prompt then reads
// its first ~0.4 s at a fraction of the speed (a 1.9K-token prompt after a pause: 1.13-1.41 s instead of 0.94). One
// warp that sleeps on the GPU counts as busy time and holds P0 / P3 at gen 4 for ~24 W instead of 6.5 W (lab/hw/
// pstate.cu, 2026-12-22), so the engine runs it for a bounded time after each request and ends it when work arrives.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace fp4::nh {

class WarmHold {
public:
    WarmHold() = default;
    WarmHold(const WarmHold&) = delete;
    WarmHold& operator=(const WarmHold&) = delete;
    ~WarmHold();

    bool init();   // the stop word in mapped memory and a stream of its own; false: no hold (the engine runs without)
    // Called while idle, at least every ~50 ms: keeps one spin queued on top of the running one, so the GPU never
    // sees a gap.
    void keep();
    void stop();   // ends the running and queued spins within ~10 us; cheap when none runs

private:
    volatile uint32_t* word_ = nullptr;   // the generation the spins run for; a new value ends them
    uint32_t* word_d_ = nullptr;
    cudaStream_t s_{};
    uint32_t gen_ = 0;
    double queued_until_ = 0;   // host ms when the spins launched so far end at the latest
    bool running_ = false;
};

}  // namespace fp4::nh
