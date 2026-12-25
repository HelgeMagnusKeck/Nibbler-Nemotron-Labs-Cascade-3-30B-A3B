// mma_sustain.cu - the tensor-core rate under sustained load (lever 62): one kind of mma, issued densely for 10-60 s,
// with operands that are random and differ from one mma to the next ("rand"), against the friendly data mma_rate used
// (one A fragment and its negation, fixed B: "const") and all zeros ("zero"). Reports TOPS and the SM clock per second.
#include "lab/common/lab.h"
#include "lab/mma/mma.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

using namespace fp4::mma;

// s8: m16n8k32 s8 x s8 -> s32 accumulate (the plain form). s8g: the prompt tiles' form (src/kern/prod/k8_core.cuh
// mma_s8g): mma from C = 0, then I2F and one FFMA per output into an f32 accumulator. nvf4: mxf4nvf4 m16n8k64 with
// UE4M3 scales (the expert products). e4m3: kind::f8f6f4 e4m3 x e4m3 k32.
enum Kind : int { S8 = 0, S8G = 1, NVF4 = 2, E4M3 = 3 };
static const char* kKindName[] = {"s8", "s8g", "nvf4", "e4m3"};
static const double kOps[] = {2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 64, 2.0 * 16 * 8 * 32};
enum Mode : int { ZERO = 0, CONST = 1, RAND = 2 };
static const char* kModeName[] = {"zero", "const", "rand"};

constexpr int NF = 8;          // operand pairs in registers; an iteration is NF mma with them, then NF with A negated
constexpr int CH = 4;          // independent accumulator chains (mma k feeds chain k % CH)
constexpr int WORDS = 64;      // per lane: A[8][4] (0..31), B[8][2] (32..47), sfa[8] (48..55), sfb[8] (56..63)

__device__ __forceinline__ void mma_s8i(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8g(float (&acc)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], float s) {
    int d[4];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(__int2float_rn(d[i]), s, acc[i]);
}

template <int KIND>
__device__ __forceinline__ void one(float (&f)[4], int (&n)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                    uint32_t sfa, uint32_t sfb, float s) {
    if constexpr (KIND == S8) mma_s8i(n, a, b);
    else if constexpr (KIND == S8G) mma_s8g(f, a, b, s);
    else if constexpr (KIND == NVF4) mma_nvf4<0, 0>(f, a, b, sfa, sfb);
    else mma_f8f6f4_e4m3(f, a, b);
}

// HALF: one pass of the positive half only, every lane's accumulators stored (the CPU check). Otherwise every
// iteration adds +P and -P per chain, so the accumulators must end at exactly 0 (the data keep every sum exact).
template <int KIND, bool HALF>
__global__ void __launch_bounds__(512) sustain_kernel(const uint32_t* src, int iters, float s, int* out, long long* cyc) {
    const int l = threadIdx.x & 31;
    const uint32_t* w = src + l * WORDS;
    uint32_t a[NF][4], an[NF][4], b[NF][2], sfa[NF], sfb[NF];
#pragma unroll
    for (int k = 0; k < NF; ++k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[k][i] = w[4 * k + i];
            an[k][i] = KIND == NVF4 ? a[k][i] ^ 0x88888888u : KIND == E4M3 ? a[k][i] ^ 0x80808080u : __vsub4(0u, a[k][i]);
        }
        b[k][0] = w[32 + 2 * k], b[k][1] = w[33 + 2 * k];
        sfa[k] = w[48 + k], sfb[k] = w[56 + k];
    }
    float f[CH][4];
    int n[CH][4];
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) f[c][i] = 0, n[c][i] = 0;
    __syncthreads();
    const long long t0 = clock64();
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < NF; ++k) one<KIND>(f[k % CH], n[k % CH], a[k], b[k], sfa[k], sfb[k], s);
        if constexpr (!HALF) {
#pragma unroll
            for (int k = 0; k < NF; ++k) one<KIND>(f[k % CH], n[k % CH], an[k], b[k], sfa[k], sfb[k], s);
        }
    }
    __syncthreads();
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
    const bool is_int = KIND == S8;
    if constexpr (HALF) {
        int* o = out + ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * CH * 4;
        for (int c = 0; c < CH; ++c)
            for (int i = 0; i < 4; ++i) o[c * 4 + i] = is_int ? n[c][i] : __float_as_int(f[c][i]);
    } else {
        int m = 0;   // 1 if any accumulator is not exactly 0 (NaN included)
        for (int c = 0; c < CH; ++c)
            for (int i = 0; i < 4; ++i) m |= is_int ? (n[c][i] != 0) : !(f[c][i] == 0.0f);
        out[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = m;
    }
}

// ------------------------------------------------------------------------------------------------ host
static std::mt19937_64 rng(62);
static uint32_t rnd(uint32_t n) { return (uint32_t)(rng() % n); }

// Operand words for one lane, per kind and mode. Every value is chosen so that each sum stays exact:
// s8 bytes -127..127 (-128 has no negation); e4m3 bytes 0x30..0x47 (0.5..3.75, random mantissa) with a random sign;
// nvf4 random codes with scale bytes from {0.5, 1, 2, 4}.
static uint32_t gen_word(int kind, int mode, int slot, int idx_in_frag, const uint32_t* first) {
    if (mode == ZERO) return slot >= 48 ? (kind == NVF4 ? 0x38383838u : 0) : 0;
    if (mode == CONST && slot < 48) {
        // mma_rate's friendly data: one A fragment for every mma, B the same per chain (pair k uses chain k % 4).
        if (slot < 32) return first[idx_in_frag];
        const int k = (slot - 32) / 2;
        return first[32 + 2 * (k % CH) + (slot & 1)];
    }
    if (slot >= 48) {   // scale words (nvf4 only uses them)
        if (kind != NVF4) return 0x7F7F7F7Fu;
        if (mode == CONST) return slot < 56 ? 0x38303840u : 0x40383038u;
        static const uint32_t pow2[] = {0x30, 0x38, 0x40, 0x48};
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j) v |= pow2[rnd(4)] << (8 * j);
        return v;
    }
    uint32_t v = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t byte;
        if (kind == NVF4) byte = rnd(256);
        else if (kind == E4M3) byte = (0x30 + rnd(24)) | (rnd(2) << 7);
        else byte = (uint32_t)(uint8_t)(int8_t)((int)rnd(255) - 127);
        v |= byte << (8 * j);
    }
    return v;
}

static std::vector<uint32_t> make_src(int kind, int mode) {
    std::vector<uint32_t> src(32 * WORDS);
    for (int l = 0; l < 32; ++l) {
        uint32_t* w = &src[l * WORDS];
        std::vector<uint32_t> first(WORDS);
        if (mode == CONST) {   // fragment 0 and the four chains' B as random words, then copied
            for (int i = 0; i < 48; ++i) first[i] = gen_word(kind, RAND, i, 0, nullptr);
        }
        for (int i = 0; i < WORDS; ++i) w[i] = gen_word(kind, mode, i, i & 3, first.data());
    }
    return src;
}

// CPU check of the positive half (s8, s8g; the layouts of lab/mma/README.md): chain c = sum over pairs k = c, c + 4.
static int check_half(int kind, const std::vector<uint32_t>& src, const int* got, float s) {
    auto sbyte = [](uint32_t w, int j) { return (int)(int8_t)(w >> (8 * j)); };
    // A[k][row][K], B[k][K][col] from the lanes' words.
    static int A[NF][16][32], B[NF][32][8];
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3;
        const uint32_t* w = &src[l * WORDS];
        for (int k = 0; k < NF; ++k)
            for (int j = 0; j < 4; ++j) {
                A[k][g][4 * t + j] = sbyte(w[4 * k + 0], j);
                A[k][g + 8][4 * t + j] = sbyte(w[4 * k + 1], j);
                A[k][g][16 + 4 * t + j] = sbyte(w[4 * k + 2], j);
                A[k][g + 8][16 + 4 * t + j] = sbyte(w[4 * k + 3], j);
                B[k][4 * t + j][g] = sbyte(w[32 + 2 * k], j);
                B[k][16 + 4 * t + j][g] = sbyte(w[33 + 2 * k], j);
            }
    }
    int bad = 0, nonzero = 0;
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3;
        for (int c = 0; c < CH; ++c)
            for (int i = 0; i < 4; ++i) {
                const int row = g + 8 * (i >> 1), col = 2 * t + (i & 1);
                long long sum = 0;
                double fsum = 0;
                for (int k = c; k < NF; k += CH) {
                    long long p = 0;
                    for (int q = 0; q < 32; ++q) p += (long long)A[k][row][q] * B[k][q][col];
                    sum += p;
                    fsum += (double)p * s;
                }
                const int v = got[(l * CH + c) * 4 + i];
                float fv;
                std::memcpy(&fv, &v, 4);
                const bool ok = kind == S8 ? v == (int)sum : (double)fv == fsum;
                if (!ok && bad++ < 4)
                    std::printf("  lane %d chain %d i %d: gpu %d / %g, cpu %lld / %g\n", l, c, i, v, fv, sum, fsum);
                nonzero += sum != 0;
            }
    }
    std::printf("CHECK %-4s rand: one pass of the positive half against the CPU, %d outputs (%d nonzero): %s\n",
                kKindName[kind], 32 * CH * 4, nonzero, bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}

static std::string wall_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    const int ms = (int)(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02d:%02d:%02d.%03d", tm.tm_hour, tm.tm_min, tm.tm_sec, ms);
    return buf;
}

template <int KIND, bool HALF>
static void launch(int blocks, int threads, const uint32_t* dsrc, int iters, float s, int* dout, long long* dcyc) {
    sustain_kernel<KIND, HALF><<<blocks, threads>>>(dsrc, iters, s, dout, dcyc);
}

static void launch_any(int kind, bool half, int blocks, int threads, const uint32_t* dsrc, int iters, float s, int* dout,
                       long long* dcyc) {
    switch (kind * 2 + (half ? 1 : 0)) {
    case 0: launch<S8, false>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    case 1: launch<S8, true>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    case 2: launch<S8G, false>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    case 3: launch<S8G, true>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    case 4: launch<NVF4, false>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    case 6: launch<E4M3, false>(blocks, threads, dsrc, iters, s, dout, dcyc); break;
    default: std::printf("no half check for this kind\n"); std::exit(1);
    }
}

static int g_sms = 0;

// One sustained run: launches of ~50 ms back to back for `seconds`, each timed by events and by clock64.
static int run(int kind, int mode, double seconds, int warps) {
    const int blocks = g_sms, threads = 32 * warps;
    const float s = 0.5f;
    const std::vector<uint32_t> src = make_src(kind, mode);
    uint32_t* dsrc;
    int* dout;
    const int max_launch = 4096;
    long long* dcyc;
    CK(cudaMalloc(&dsrc, src.size() * 4));
    CK(cudaMemcpy(dsrc, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dout, sizeof(int) * (size_t)blocks * threads * CH * 4));
    CK(cudaMalloc(&dcyc, sizeof(long long) * (size_t)blocks * max_launch));
    int fail = 0;
    if ((kind == S8 || kind == S8G) && mode == RAND) {
        launch_any(kind, true, 1, 32, dsrc, 1, s, dout, dcyc);
        CK(cudaGetLastError());
        std::vector<int> got(32 * CH * 4);
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        fail |= check_half(kind, src, got.data(), s);
    }
    // iterations for ~50 ms per launch
    int iters = 1024;
    {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        launch_any(kind, false, blocks, threads, dsrc, iters, s, dout, dcyc);
        CK(cudaEventRecord(e0));
        launch_any(kind, false, blocks, threads, dsrc, iters, s, dout, dcyc);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        iters = (int)std::max(64.0, std::min(1e8, iters * 50.0 / std::max(ms, 0.001f)));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    const double work = (double)blocks * warps * iters * 2 * NF * kOps[kind];   // ops per launch
    const double mma_per_sm = (double)warps * iters * 2 * NF;
    std::vector<cudaEvent_t> ev(max_launch + 1);
    for (auto& e : ev) CK(cudaEventCreate(&e));
    std::printf("RUN   %s %s %.0f s, %d warps/SM, %d iterations (%d mma per warp) per launch, start %s\n",
                kKindName[kind], kModeName[mode], seconds, warps, iters, iters * 2 * NF, wall_now().c_str());
    std::fflush(stdout);
    const auto h0 = std::chrono::steady_clock::now();
    CK(cudaEventRecord(ev[0]));
    int nl = 0;
    while (nl < max_launch) {
        launch_any(kind, false, blocks, threads, dsrc, iters, s, dout, dcyc + (size_t)nl * blocks);
        CK(cudaEventRecord(ev[nl + 1]));
        ++nl;
        if (nl >= 2) CK(cudaEventSynchronize(ev[nl - 1]));   // at most two launches queued
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count() >= seconds) break;
    }
    CK(cudaEventSynchronize(ev[nl]));
    CK(cudaGetLastError());
    std::vector<long long> cyc((size_t)nl * blocks);
    CK(cudaMemcpy(cyc.data(), dcyc, sizeof(long long) * cyc.size(), cudaMemcpyDeviceToHost));
    std::vector<int> o((size_t)blocks * threads);
    CK(cudaMemcpy(o.data(), dout, sizeof(int) * o.size(), cudaMemcpyDeviceToHost));
    int nz = 0;
    for (int v : o) nz += v != 0;
    if (nz) {
        std::printf("FAIL  %s %s: %d threads' accumulators did not return to exactly 0\n", kKindName[kind], kModeName[mode], nz);
        fail = 1;
    }
    // per launch: GPU time (event to event), SM cycles (the slowest block), end time since the start
    std::vector<double> ms(nl), end_s(nl), cyc_l(nl);
    double acc = 0;
    for (int i = 0; i < nl; ++i) {
        float t = 0;
        CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
        ms[i] = t, acc += t, end_s[i] = acc / 1e3;
        long long cm = 0;
        for (int b = 0; b < blocks; ++b) cm = std::max(cm, cyc[(size_t)i * blocks + b]);
        cyc_l[i] = (double)cm;
    }
    auto window = [&](double t0, double t1, double& tops, double& ghz, double& mpc) {
        double w = 0, tm = 0, cy = 0;
        for (int i = 0; i < nl; ++i)
            if (end_s[i] > t0 && end_s[i] <= t1) w += work, tm += ms[i], cy += cyc_l[i];
        tops = tm > 0 ? w / (tm * 1e-3) / 1e12 : 0;
        ghz = tm > 0 ? cy / (tm * 1e6) : 0;
        mpc = cy > 0 ? mma_per_sm * (w / work) / cy : 0;
        return tm > 0;
    };
    const double total = end_s[nl - 1];
    for (int sec = 0; sec < (int)std::ceil(total); ++sec) {
        double tops, ghz, mpc;
        if (window(sec, sec + 1, tops, ghz, mpc))
            std::printf("SLICE %s %s t=%3d s | %6.1f TOPS | %5.3f GHz | %5.3f mma/clk/SM\n", kKindName[kind],
                        kModeName[mode], sec, tops, ghz, mpc);
    }
    const double cuts[][2] = {{0, 1}, {0, 10}, {10, 30}, {30, 60}, {std::max(0.0, total - 5), total}, {0, total}};
    const char* cut_name[] = {"first 1 s", "0-10 s", "10-30 s", "30-60 s", "last 5 s", "whole"};
    std::printf("SUM   %s %s %d warps |", kKindName[kind], kModeName[mode], warps);
    for (int c = 0; c < 6; ++c) {
        double tops, ghz, mpc;
        if (window(cuts[c][0], cuts[c][1], tops, ghz, mpc)) std::printf(" %s %.1f TOPS %.2f GHz |", cut_name[c], tops, ghz);
    }
    std::printf(" end %s\n", wall_now().c_str());
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    char name[64];
    std::snprintf(name, sizeof name, "%s %s %.0f s, one launch", kKindName[kind], kModeName[mode], seconds);
    lab::report(name, 0, lab::Timing{sorted.front(), sorted[sorted.size() / 2]});
    for (auto& e : ev) CK(cudaEventDestroy(e));
    CK(cudaFree(dsrc));
    CK(cudaFree(dout));
    CK(cudaFree(dcyc));
    return fail;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: mma_sustain <kind>:<mode>:<seconds>[:<warps/SM>] ...  kinds s8 s8g nvf4 e4m3, modes zero const rand\n"
                    "       (runs in the order given, back to back; default 8 warps per SM)\n");
        return 1;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    std::printf("mma_sustain: %s, %d SMs\n", prop.name, g_sms);
    int fail = 0;
    for (int i = 1; i < argc; ++i) {
        char kind_s[16] = {}, mode_s[16] = {};
        double sec = 10;
        int warps = 8;
        const char* a = argv[i];
        const char* c1 = std::strchr(a, ':');
        const char* c2 = c1 ? std::strchr(c1 + 1, ':') : nullptr;
        if (!c1 || !c2 || c1 - a >= 15 || c2 - c1 - 1 >= 15) {
            std::printf("bad run spec %s\n", a);
            return 1;
        }
        std::memcpy(kind_s, a, c1 - a);
        std::memcpy(mode_s, c1 + 1, c2 - c1 - 1);
        sec = std::atof(c2 + 1);
        if (const char* c3 = std::strchr(c2 + 1, ':')) warps = std::atoi(c3 + 1);
        int kind = -1, mode = -1;
        for (int k = 0; k < 4; ++k)
            if (!std::strcmp(kind_s, kKindName[k])) kind = k;
        for (int m = 0; m < 3; ++m)
            if (!std::strcmp(mode_s, kModeName[m])) mode = m;
        if (kind < 0 || mode < 0 || sec <= 0 || warps < 1 || warps > 16) {
            std::printf("bad run spec %s\n", a);
            return 1;
        }
        fail |= run(kind, mode, sec, warps);
    }
    std::printf("%s\n", fail ? "mma_sustain: FAIL" : "mma_sustain: all checks passed");
    return fail;
}
