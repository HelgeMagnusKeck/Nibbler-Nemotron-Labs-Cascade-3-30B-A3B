// pstate.cu - lab: what an idle pause costs the next piece of work. After about two seconds without work the laptop's
// GPU drops to P8 (210 MHz, memory 405 MHz, PCIe gen 1) and needs about 0.4 s to climb back. Measures a fixed piece of
// work (a 256 MB copy from pinned memory, then a compute kernel on every SM) right after the same work and after an
// idle pause, with and without a keeper thread that launches a small kernel every P ms during the pause.
// Usage: lab_pstate [pause seconds = 3]
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include <cuda_runtime.h>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

__global__ void burn(float* out, int iters) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f;
    for (int i = 0; i < iters; ++i) a = fmaf(a, b, 1e-7f);
    if (a == 12345.f) out[0] = a;  // never true: keeps the loop
}

// One block that waits `ns` on the GPU's own clock: a load the driver sees as busy time.
__global__ void spin(long long ns) {
    long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
        long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 >= ns) break;
        __nanosleep(1000);
    }
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void stamp(const char* what) {
    SYSTEMTIME st;
    GetLocalTime(&st);
    std::printf("  %02d:%02d:%02d.%03d %s\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, what);
}

struct Work {
    void* host = nullptr;
    void* dev = nullptr;
    float* out = nullptr;
    size_t bytes = 256u << 20;
    cudaStream_t s{};
    double run(double* copy_ms) {
        double t0 = now_ms();
        CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
        double t1 = now_ms();
        burn<<<36 * 8, 256, 0, s>>>(out, 200000);
        CK(cudaStreamSynchronize(s));
        *copy_ms = t1 - t0;
        return now_ms() - t0;
    }
};

}  // namespace

int main(int argc, char** argv) {
    double pause_s = argc > 1 ? std::atof(argv[1]) : 3.0;
    Work w;
    CK(cudaMallocHost(&w.host, w.bytes));
    CK(cudaMalloc(&w.dev, w.bytes));
    CK(cudaMalloc(&w.out, 64));
    CK(cudaStreamCreateWithFlags(&w.s, cudaStreamNonBlocking));
    cudaStream_t ks;
    CK(cudaStreamCreateWithFlags(&ks, cudaStreamNonBlocking));

    struct Cfg {
        const char* name;
        int period_ms;    // 0: no keeper
        long long busy_ns;  // spin length of each keeper kernel
    } cfgs[] = {
        {"no keeper", 0, 0},
        {"5 ms every 50 ms", 50, 5000000},
        {"10 ms every 50 ms", 50, 10000000},
        {"25 ms every 50 ms", 50, 25000000},
        {"50 ms back to back", 50, 50000000},
        {"200 ms back to back", 200, 200000000},
        {"no keeper (again)", 0, 0},
    };
    double c;
    for (int i = 0; i < 3; ++i) w.run(&c);
    std::printf("pause %.1f s; work = 256 MB copy from pinned memory + compute on every SM\n", pause_s);
    for (const Cfg& g : cfgs) {
        w.run(&c);
        double warm_c, warm = w.run(&warm_c);
        std::atomic<bool> stop{false};
        std::thread keeper;
        stamp((std::string("idle start: ") + g.name).c_str());
        if (g.period_ms > 0)
            keeper = std::thread([&] {
                while (!stop.load(std::memory_order_relaxed)) {
                    spin<<<1, 32, 0, ks>>>(g.busy_ns);
                    std::this_thread::sleep_for(std::chrono::milliseconds(g.period_ms));
                }
            });
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(pause_s * 1000)));
        stop = true;
        if (keeper.joinable()) keeper.join();
        stamp("idle end");
        double cold_c, cold = w.run(&cold_c);
        std::printf("%-20s warm %6.1f ms (copy %5.1f)   after pause %6.1f ms (copy %5.1f)   +%.1f ms\n", g.name, warm,
                    warm_c, cold, cold_c, cold - warm);
        CK(cudaStreamSynchronize(ks));
    }
    return 0;
}
