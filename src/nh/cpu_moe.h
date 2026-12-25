// cpu_moe.h - the routed experts the GPU does not hold, computed by the cores at decode: a pool of pinned threads
// that spin on the MoeJob word the GPU writes (nh.h), run the 4-bit products (AVX-VNNI, R8 layout) and answer in
// MoeDone. One expert read from RAM serves every token row that chose it.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/nh/nh.h"

namespace fp4::nh {

// Where each routed expert's two R8 matrices are in system RAM; null for an expert the GPU holds (the GPU never
// hands those to the cores).
struct CpuExperts {
    struct Expert { R8 up, down; };
    Expert e[kMoeLayers][kExperts]{};
};

// A prompt chunk's share of one MoE layer for the cores (prefill_run): expert-major, so each expert's weights are read
// from RAM once for all the rows that chose it. The token rows come quantised as quant_s8 writes them; the answer is
// y[t] = sum over token t's rows of w * expert(x[t]), written for the tokens listed (others untouched).
struct RowsJob {
    int layer = 0;
    int nexp = 0;
    int expert[kExperts]{};
    int row0[kExperts + 1]{};        // expert i's rows are [row0[i], row0[i + 1])
    const int* tok = nullptr;        // [rows] the token of each row
    const float* w = nullptr;        // [rows] its routing weight
    const int* toks = nullptr;       // the tokens with at least one row
    int ntoks = 0;
    const int8_t* xq = nullptr;      // [tokens][kHidden]
    const int32_t* xc = nullptr;     // [tokens][kHidden / 16]
    const float* xs = nullptr;       // [tokens][kHidden / 16]
    float* y = nullptr;              // [tokens][kHidden]
    volatile uint32_t* done = nullptr;   // set to seq once y is written (mapped: the GPU waits on it)
    uint32_t seq = 0;
    volatile double* took = nullptr;     // if set: the job's seconds, written before done
};

struct CpuMoeOptions {
    int p_threads_per_core = 1;   // 1 or 2 (SMT); lab/hw: one per P-core plus the E-cores read fastest
    bool use_e_cores = true;
};

class CpuMoe {
public:
    // job/done: mapped host memory the GPU reads and writes. Starts the threads; they spin until stop().
    // hint (may be null): the GPU's guess of the next job's experts, read ahead into the caches.
    CpuMoe(const CpuExperts* experts, MoeJob* job, MoeDone* done, CpuMoeOptions opt = {}, const MoeHint* hint = nullptr);
    ~CpuMoe();
    CpuMoe(const CpuMoe&) = delete;
    CpuMoe& operator=(const CpuMoe&) = delete;

    void stop();
    // The threads park after kParkMs without work (an idle server takes no cores); the host calls wake() before it
    // launches GPU work that hands jobs or hints to the cores. Cheap when they are awake.
    void wake();
    int threads() const { return nthreads_; }
    uint64_t jobs_served() const { return served_.load(std::memory_order_relaxed); }
    uint64_t hints_read() const { return hints_.load(std::memory_order_relaxed); }
    // The read-ahead's aim over the jobs a hint was read for: experts guessed, experts the job needed, and both.
    struct HintStats { uint64_t jobs = 0, guessed = 0, needed = 0, hit = 0; };
    HintStats hint_stats() const {
        return {hint_jobs_.load(std::memory_order_relaxed), hint_guessed_.load(std::memory_order_relaxed),
                hint_needed_.load(std::memory_order_relaxed), hint_hit_.load(std::memory_order_relaxed)};
    }
    double busy_seconds() const;   // the leader's time between seeing a job and answering it
    std::string report() const;    // where the jobs' time went (up / down phases, read-ahead); not while serving

    // The work of one job, callable directly (tests): fills done->y for job->rows rows. Uses the pool.
    void serve(const MoeJob& job, MoeDone& done);
    // Hands a RowsJob to the pool and returns; the pool sets *job->done = job->seq when finished. The job and its
    // arrays stay valid and unchanged until then; one at a time.
    void post(const RowsJob* job);
    std::string rows_report() const;   // RowsJob time per phase; not while serving

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int nthreads_ = 0;
    std::atomic<uint64_t> served_{0};
    std::atomic<uint64_t> hints_{0};
    std::atomic<uint64_t> hint_jobs_{0}, hint_guessed_{0}, hint_needed_{0}, hint_hit_{0};
};

// The single-threaded products of one R8 matrix for `rows` activation rows (tests and the pool's work items).
// Signed: x as int8 (xq, [rows][k]) with xc = -12 x the sum of each 16 values and one scale per 16 (xs), both
// [rows][k / 16]. Unsigned: x as u8 (xa), xs. out[row][n] for row groups [g0, g1) of the matrix.
void cpu_gemv_signed(const R8& m, int rows, const int8_t* const* xq, const int32_t* const* xc, const float* const* xs,
                     int g0, int g1, float* const* out);
void cpu_gemv_unsigned(const R8& m, int rows, const uint8_t* const* xa, const float* const* xs, int g0, int g1,
                       float* const* out);
// int8 / u8 quantisation with one scale per 16 values (n % 16 == 0); quant_s8 also writes c[b] = -12 x the sum of
// block b's int8 values.
void quant_s8(const float* x, int n, int8_t* q, int32_t* c, float* s);
void quant_u8(const float* x, int n, uint8_t* a, float* s);

}  // namespace fp4::nh
