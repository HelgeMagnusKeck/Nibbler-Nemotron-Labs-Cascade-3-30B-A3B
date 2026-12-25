// lab/hw/gemvlist.cu - the decode step's GPU experts: gemv_r8_list (one row, the layer's GPU experts out of a table)
// timed inside a CUDA graph for 1-6 experts, up (1856 x 2688) and down (2688 x 1856), against the bytes it must read;
// then a whole MoE layer's GPU part (shared expert 3712 wide plus the experts, up and down) as four launches and as two
// (gemv_r8_moe).
// Usage: lab_gemvlist [reps] [pool experts] [scatter 0/1]: with a pool of N experts (5.6 MB each) and scatter 1 each
// call's experts are drawn at random from the pool, as the adaptive hot set leaves a layer's experts over VRAM.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "src/nh/kernels.h"
#include "src/nh/nh.h"

using namespace fp4::nh;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int kPool = argc > 2 ? std::atoi(argv[2]) : 64;   // experts to cycle through (L2 holds none between calls)
    const bool scatter = argc > 3 && std::atoi(argv[3]) != 0;
    const int smode = argc > 4 ? std::atoi(argv[4]) : 0;   // scale bytes: 0 random & 0x77, 1 all 0x38, 2 random 0..127
    uint8_t* w = nullptr;
    CK(cudaMalloc(&w, kPool * kExpertBytes));
    {
        std::vector<uint8_t> h(kExpertBytes);
        uint32_t r = 12345;
        for (auto& b : h) { r = r * 1664525u + 1013904223u; b = static_cast<uint8_t>(r >> 24) & 0x77; }   // no NaN scales
        auto fill_scales = [&](uint64_t off, uint64_t bytes) {
            for (uint64_t i = 0; i < bytes; ++i) {
                r = r * 1664525u + 1013904223u;
                if (smode == 1) h[off + i] = 0x38;
                else if (smode == 2) h[off + i] = static_cast<uint8_t>(r >> 24) & 0x7f;
            }
        };
        if (smode) {
            fill_scales(r8_nib_bytes(kInter, kHidden), r8_scl_bytes(kInter, kHidden));
            fill_scales(kExpertUpBytes + r8_nib_bytes(kHidden, kInter), r8_scl_bytes(kHidden, kInter));
        }
        for (int e = 0; e < kPool; ++e) CK(cudaMemcpy(w + e * kExpertBytes, h.data(), kExpertBytes, cudaMemcpyHostToDevice));
    }
    std::vector<R8Dev> up(kPool), down(kPool);
    for (int e = 0; e < kPool; ++e) {
        uint8_t* b = w + e * kExpertBytes;
        up[e] = {b, b + r8_nib_bytes(kInter, kHidden), 1.0f};
        down[e] = {b + kExpertUpBytes, b + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), 1.0f};
    }
    R8Dev *tu, *td;
    int *list, *count;
    float *x, *hh, *y;
    CK(cudaMalloc(&tu, kPool * sizeof(R8Dev)));
    CK(cudaMalloc(&td, kPool * sizeof(R8Dev)));
    CK(cudaMemcpy(tu, up.data(), kPool * sizeof(R8Dev), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(td, down.data(), kPool * sizeof(R8Dev), cudaMemcpyHostToDevice));
    const int calls = std::min(kPool / kTopK, 10);   // one list per call, distinct experts throughout
    CK(cudaMalloc(&list, calls * kTopK * 4));
    CK(cudaMalloc(&count, calls * 4));
    CK(cudaMalloc(&x, kHidden * 4));
    CK(cudaMalloc(&hh, kTopK * kInter * 4));
    CK(cudaMalloc(&y, kTopK * kHidden * 4));
    CK(cudaMemset(x, 0, kHidden * 4));
    std::vector<int> hl(calls * kTopK);
    {
        std::vector<int> perm(kPool);
        for (int i = 0; i < kPool; ++i) perm[i] = i;
        uint32_t r = 777;
        if (scatter)
            for (int i = kPool - 1; i > 0; --i) { r = r * 1664525u + 1013904223u; std::swap(perm[i], perm[r % (i + 1)]); }
        for (int i = 0; i < calls * kTopK; ++i) hl[i] = perm[i];
    }
    CK(cudaMemcpy(list, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
    const uint64_t shb = r8_bytes(kSharedInter, kHidden);   // the shared expert's up; its down has as many
    uint8_t* shw = nullptr;
    CK(cudaMalloc(&shw, calls * 2 * shb));
    CK(cudaMemset(shw, 0x11, calls * 2 * shb));
    std::vector<R8> shu(calls), shd(calls);
    for (int c = 0; c < calls; ++c) {
        uint8_t* b = shw + c * 2 * shb;
        shu[c] = R8{b, b + r8_nib_bytes(kSharedInter, kHidden), 1.0f, kSharedInter, kHidden};
        shd[c] = R8{b + shb, b + shb + r8_nib_bytes(kHidden, kSharedInter), 1.0f, kHidden, kSharedInter};
    }
    float *shh, *sho;
    CK(cudaMalloc(&shh, kSharedInter * 4));
    CK(cudaMalloc(&sho, kHidden * 4));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("gemv_r8_list in a graph, %d calls per graph, median of 5 graphs; one expert: up %.2f MB, down %.2f MB\n",
                calls, kExpertUpBytes / 1e6, kExpertDownBytes / 1e6);
    for (int part = 0; part < 4; ++part) {
        for (int n = 1; n <= kTopK; ++n) {
            std::vector<int> hc(calls, n);
            CK(cudaMemcpy(count, hc.data(), calls * 4, cudaMemcpyHostToDevice));
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < reps; ++r)
                for (int c = 0; c < calls; ++c) {
                    const int* lc = list + c * kTopK;
                    if (part == 0) gemv_r8_list(tu, lc, count + c, kInter, kHidden, x, 0, hh, kInter, Epi::relu2, s);
                    else if (part == 1) gemv_r8_list(td, lc, count + c, kHidden, kInter, hh, kInter, y, kHidden, Epi::store, s);
                    else if (part == 2) {
                        gemv_r8(shu[c], x, kHidden, shh, kSharedInter, 1, Epi::relu2, s);
                        gemv_r8(shd[c], shh, kSharedInter, sho, kHidden, 1, Epi::store, s);
                        gemv_r8_list(tu, lc, count + c, kInter, kHidden, x, 0, hh, kInter, Epi::relu2, s);
                        gemv_r8_list(td, lc, count + c, kHidden, kInter, hh, kInter, y, kHidden, Epi::store, s);
                    } else {
                        gemv_r8_moe(tu, lc, count + c, kInter, kHidden, x, 0, hh, kInter, R8Dev{shu[c].nib, shu[c].scl, 1.0f},
                                    kSharedInter, kHidden, x, shh, Epi::relu2, s);
                        gemv_r8_moe(td, lc, count + c, kHidden, kInter, hh, kInter, y, kHidden, R8Dev{shd[c].nib, shd[c].scl, 1.0f},
                                    kHidden, kSharedInter, shh, sho, Epi::store, s);
                    }
                }
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
            std::vector<float> t;
            for (int i = 0; i < 5; ++i) {
                CK(cudaEventRecord(e0, s));
                CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                t.push_back(ms);
            }
            std::sort(t.begin(), t.end());
            const double us = t[2] * 1e3 / (reps * calls);
            const double bytes = part < 2 ? n * double(kExpertUpBytes) : n * double(kExpertBytes) + 2.0 * shb;
            static const char* name[] = {"up  ", "down", "layer, 4 launches", "layer, 2 launches"};
            std::printf("%s %d experts: %6.2f us = %5.1f GB/s\n", name[part], n, us, bytes / us / 1e3);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
        }
    }
    return 0;
}
