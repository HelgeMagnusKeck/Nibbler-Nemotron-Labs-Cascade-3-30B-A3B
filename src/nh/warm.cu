// warm.cu - the warm hold (warm.h): one warp that sleeps on the GPU in slices of 100 ms and ends early when the host
// writes a new generation to the stop word.
#include "src/nh/warm.h"

#include <chrono>

namespace fp4::nh {

namespace {

constexpr long long kSliceNs = 100'000'000;
constexpr double kSliceMs = 100.0;

__global__ void hold_spin(const volatile uint32_t* word, uint32_t gen, long long ns) {
    long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*word == gen) {
        long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 >= ns) break;
        __nanosleep(8000);
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

WarmHold::~WarmHold() {
    stop();
    if (s_) {
        cudaStreamSynchronize(s_);
        cudaStreamDestroy(s_);
    }
    if (word_) cudaFreeHost(const_cast<uint32_t*>(word_));
}

bool WarmHold::init() {
    void* p = nullptr;
    if (cudaHostAlloc(&p, 64, cudaHostAllocMapped) != cudaSuccess) return false;
    word_ = static_cast<volatile uint32_t*>(p);
    *word_ = gen_;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&word_d_), p, 0) != cudaSuccess) return false;
    return cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking) == cudaSuccess;
}

void WarmHold::keep() {
    if (!s_) return;
    double t = now_ms();
    if (queued_until_ < t) queued_until_ = t;
    // Keep at most one slice queued behind the running one.
    while (queued_until_ - t < 1.5 * kSliceMs) {
        hold_spin<<<1, 32, 0, s_>>>(word_d_, gen_, kSliceNs);
        queued_until_ += kSliceMs;
    }
    running_ = true;
}

void WarmHold::stop() {
    if (!running_) return;
    *word_ = ++gen_;
    running_ = false;
    queued_until_ = 0;
}

}  // namespace fp4::nh
