// tests/ds4_index_score_tc.cu - the indexer's scores on the tensor cores (index_score's tc kernel) against the CUDA
// cores' kernel: packed FP4 keys (kKvFp4p: E2M1 codes, a power-of-two scale a 32) and FP4-quantized queries, a decode window's
// rows and a prompt slab's, the shared rows and the candidates' (each query its own blocks of positions), per-query
// limits - the same -inf everywhere, the finite scores within FP32's rounding of each other (the products are exact,
// their sums run in another order), and how many of each row's top 512 positions the two agree on.
//   nvcc -O3 -std=c++17 -arch=native -I include -I src/ds4 tests/ds4_index_score_tc.cu src/ds4/ds4_kernels.cu \
//        src/ds4/ds4_host_ar.cpp -Xcompiler -mavx2,-mfma,-mf16c -o build/ds4_index_score_tc
//   (or with CMake, CUDA or HIP: cmake --build build --target ds4_index_score_tc; on RDNA 3 the WMMAs' kernel)
//   DS4_INDEX_TC=1 build/ds4_index_score_tc   (CUDA: the engine's default is the CUDA cores' kernel; RDNA 3 / 3.5:
//   the WMMAs' by default, DS4_INDEX_TC=0 off)
#include "ds4_kernels.cuh"
#include "ds4_pdl.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

using namespace maya::ds4;

static float fp4h(unsigned c) {   // (fp4v on the host)
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

int main() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> code(0, 15), sexp(-6, 3), cbyte(121, 130);
    std::normal_distribution<float> nd;
    const int HD = 128, H = 32, k = 512;
    const size_t RB = kv_row_bytes(kKvFp4p, HD);   // (the cache's rows: codes, scales, padded to 16)
    int fails = 0;
    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const char* dp_env = std::getenv("MAYA_DS4_INDEX_DP4A");
    if (!dp_env) dp_env = std::getenv("DS4_INDEX_DP4A");
    const bool dp4a = dp_env && std::strcmp(dp_env, "1") == 0;
    if (dp4a && (prop.major != 7 || prop.minor != 0)) {
        std::fprintf(stderr, "DP4A test requires sm_70\n");
        return 2;
    }
    if (dp4a && !index_rows_ok()) {
        std::fprintf(stderr, "DP4A multi-row dispatch gate is unexpectedly inactive\n");
        return 2;
    }
#else
    const bool dp4a = false;
#if defined(MAYA_USE_HIP)
    if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 && !index_rows_ok()) {
        std::fprintf(stderr, "HIP gfx1030 multi-row SDOT4 dispatch gate is inactive\n");
        return 2;
    }
#endif
#endif
#if defined(MAYA_USE_HIP)
    std::printf("device %d: %s (%s)\n", dev, prop.name, prop.gcnArchName);
#else
    std::printf("device %d: %s (compute capability %d.%d)\n", dev, prop.name, prop.major, prop.minor);
#endif
    struct Case { int n, T; bool cand, edge = false; };
    std::vector<Case> cases = {Case{1000, 1, false}, Case{65536, 3, false}, Case{131072, 6, false}, Case{20000, 64, false},
                               Case{65536, 3, true}, Case{40000, 16, true}, Case{131072, 64, false}};
#if defined(MAYA_USE_HIP)
    // (edge: a quarter of the key blocks' scale bytes 0 - a zero block, as ue8m0_val reads it - 1 (the cache's for an
    // all-zero block) or 2, beside ordinary blocks in the same rows: RDNA 3's kernel takes the scales as ue8m0_val
    // does; the sm80 kernel's 2^(ea + eq) assumes normal powers of two)
    cases.push_back(Case{20000, 6, false, true});
    cases.push_back(Case{20000, 1, true, true});
    // (decode windows of 5 and 6 queries: two blocks of up to 3 there - a 130K prompt's 32768 keys, a 512K one's)
    cases.push_back(Case{32768, 6, false});
    cases.push_back(Case{32768, 5, false});
    cases.push_back(Case{131072, 5, false});
#endif
    if (dp4a) {
        cases.clear();
        for (int n : {16384, 131072, 367000, 524288})
            for (int T : {1, 4, 6}) cases.push_back(Case{n, T, false});
        for (int T : {2, 3, 5}) cases.push_back(Case{131073, T, false});
        for (int T : {1, 4, 6}) cases.push_back(Case{524288, T, true});
        cases.push_back(Case{32773, 6, false, true});
        cases.push_back(Case{16645, 4, false});
    }
    for (Case cs : cases) {
        const int n = cs.n, T = cs.T, blk = 8, nb = (n + blk - 1) / blk;
        std::vector<uint8_t> keys((size_t) n * RB);
        for (int p = 0; p < n; ++p) {
            uint8_t* r = keys.data() + (size_t) p * RB;
            for (int b = 0; b < HD / 2; ++b) r[b] = (uint8_t) (code(rng) | (code(rng) << 4));
            for (int b = 0; b < HD / 32; ++b)
                r[HD / 2 + b] = (uint8_t) (cs.edge && code(rng) < 4 ? code(rng) % 3 : cbyte(rng));
        }
        std::vector<float> q((size_t) T * H * HD), w((size_t) T * 64);
        for (size_t i = 0; i < q.size(); i += 32) {   // (a 32's codes times its power of two: quant 3's grid)
            const float sc = std::ldexp(1.0f, sexp(rng));
            for (int j = 0; j < 32; ++j) q[i + j] = fp4h((unsigned) code(rng)) * sc;
        }
        for (float& x : w) x = nd(rng) * 0.1f;
        Rows lim;
        std::vector<int> cand;
        int cmax = 0;
        if (T <= 16)
            for (int t = 0; t < T; ++t) {   // (per-query limits: the later queries see more)
                lim.n[t] = n - (T - 1 - t) * 37;
                lim.k[t] = std::min(k, lim.n[t]);
            }
        else {   // (a prompt slab's rows: generated, query t at position n - T + t)
            lim.gen = 1;
            lim.p0 = n - T;
            lim.R = 1;
            lim.kcap = k;
        }
        Rows cl = lim;
        if (cs.cand) {   // each query 2048 random blocks (its own), the first k of them counted
            cmax = 2048;
            cand.resize((size_t) T * cmax);
            std::uniform_int_distribution<int> bd(0, nb - 1);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < cmax; ++j) cand[(size_t) t * cmax + j] = bd(rng);
                cl.k[t] = cmax - t * 3;
            }
        }
        const int ncols = cs.cand ? cmax * blk : n;
        uint8_t* dk;
        float *dq, *dw, *o1, *o2;
        int* dc = nullptr;
        cudaMalloc(&dk, keys.size());
        cudaMalloc(&dq, q.size() * 4);
        cudaMalloc(&dw, w.size() * 4);
        cudaMalloc(&o1, (size_t) T * ncols * 4);
        cudaMalloc(&o2, (size_t) T * ncols * 4);
        cudaMemcpy(dk, keys.data(), keys.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        if (cs.cand) {
            cudaMalloc(&dc, cand.size() * 4);
            cudaMemcpy(dc, cand.data(), cand.size() * 4, cudaMemcpyHostToDevice);
        }
        const Rows& r = cs.cand ? cl : lim;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        if (dp4a) {
            graphs::Journal journal;
            graphs::t_journal = &journal;
            graphs::t_mode = graphs::Mode::kFill;
            index_score(dq, dw, dk, H, HD, T, ncols, dc, cmax, cs.cand ? blk : 1, r, o2, ncols, nullptr, kKvFp4p, true);
            graphs::t_mode = graphs::Mode::kEager;
            graphs::t_journal = nullptr;
            const bool mq = !cs.cand && T > 1;
            const int nargs = mq ? 7 : 12;
            if (journal.bad || journal.e.size() != 1 || !journal.e[0].dyn || journal.e[0].n != nargs ||
                journal.e[0].grid.y != (unsigned) (mq ? 1 : T) || journal.e[0].smem != 0) {
                std::fprintf(stderr, "Incorrect DP4A dispatch, n=%d T=%d\n", n, T);
                return 1;
            }
        }
#endif
        index_score(dq, dw, dk, H, HD, T, ncols, dc, cmax, cs.cand ? blk : 1, r, o1, ncols, nullptr, kKvFp4p, false);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        float ms[2] = {};
        for (int tc = 0; tc < 2; ++tc) {
            auto launch = [&] {
                index_score(dq, dw, dk, H, HD, T, ncols, dc, cmax, cs.cand ? blk : 1, r, tc ? o2 : o1, ncols, nullptr,
                            kKvFp4p, tc == 1);
            };
            for (int it = 0; it < 5; ++it) launch();
            float trials[5];
            for (int rep = 0; rep < 5; ++rep) {
                cudaEventRecord(a);
                for (int it = 0; it < 20; ++it) launch();
                cudaEventRecord(b);
                const cudaError_t err = cudaEventSynchronize(b);
                if (err != cudaSuccess) {
                    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
                    return 1;
                }
                cudaEventElapsedTime(&trials[rep], a, b);
            }
            std::sort(trials, trials + 5);
            ms[tc] = trials[2];
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        std::vector<float> h1((size_t) T * ncols), h2(h1.size());
        cudaMemcpy(h1.data(), o1, h1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), o2, h2.size() * 4, cudaMemcpyDeviceToHost);
        bool masks = true;
        double worst = 0.0, agree = 0.0, max_abs = 0.0;
        int min_overlap = k;
        for (int t = 0; t < T; ++t) {
            const float* x = h1.data() + (size_t) t * ncols;
            const float* y = h2.data() + (size_t) t * ncols;
            float mx = 0.0f;
            for (int i = 0; i < ncols; ++i)
                if (std::isfinite(x[i])) mx = std::max(mx, std::fabs(x[i]));
            for (int i = 0; i < ncols; ++i) {
                if (std::isfinite(x[i]) && std::isfinite(y[i])) {
                    const double err = std::fabs((double) x[i] - (double) y[i]);
                    max_abs = std::max(max_abs, err);
                    worst = std::max(worst, err / std::max((double) mx, 1e-30));
                } else if (!(x[i] == -INFINITY && y[i] == -INFINITY)) {
                    masks = false;
                }
            }
            std::vector<int> ia(ncols), ib(ncols);
            for (int i = 0; i < ncols; ++i) ia[i] = ib[i] = i;
            const int kk = std::min(k, ncols);
            std::partial_sort(ia.begin(), ia.begin() + kk, ia.end(), [&](int u, int v) { return x[u] > x[v] || (x[u] == x[v] && u < v); });
            std::partial_sort(ib.begin(), ib.begin() + kk, ib.end(), [&](int u, int v) { return y[u] > y[v] || (y[u] == y[v] && u < v); });
            std::sort(ia.begin(), ia.begin() + kk);
            std::sort(ib.begin(), ib.begin() + kk);
            std::vector<int> both;
            std::set_intersection(ia.begin(), ia.begin() + kk, ib.begin(), ib.begin() + kk, std::back_inserter(both));
            min_overlap = std::min(min_overlap, (int) both.size());
            agree += (double) both.size() / kk / T;
        }
        const bool ok = masks && worst < (dp4a ? 1e-5 : 2e-5) && (!dp4a || min_overlap >= k - 1);
        std::printf("n=%6d T=%d%s%s abs=%.8g rel=%.3e top%d=%.6f min=%d/%d fp32=%.2fus opt=%.2fus speedup=%.3fx %s\n",
                    n, T, cs.cand ? " cand" : "", cs.edge ? " edge" : "", max_abs, worst, k, agree, min_overlap, k,
                    1000.0 * ms[0] / 20, 1000.0 * ms[1] / 20, ms[0] / ms[1], ok ? "PASS" : "FAIL");
        fails += !ok;
        cudaFree(dk);
        cudaFree(dq);
        cudaFree(dw);
        cudaFree(o1);
        cudaFree(o2);
        if (dc) cudaFree(dc);
    }
    if (index_rows_ok()) {
        // Multi-conversation index_score_rows() parity test: distinct key tables, unequal context lengths,
        // candidate and unrestricted scoring, up to 16 rows total, compared against independent per-run index_score().
        struct MultiCase {
            std::vector<int> run_lens;
            std::vector<int> seq_ns;
            bool cand;
        };
        const std::vector<MultiCase> mcases = {
            {{4, 4}, {8192, 16384}, false},
            {{5, 5, 5}, {4096, 12288, 24576}, false},
            {{1, 4, 5, 6}, {2048, 8192, 16384, 32768}, false},
            {{4, 4, 4, 4}, {32768, 40960, 49152, 65536}, true},
        };
        for (const MultiCase& mc : mcases) {
            const int nconv = (int) mc.run_lens.size();
            const int blk = 8;
            int T = 0, nmax = 0;
            for (int c = 0; c < nconv; ++c) {
                T += mc.run_lens[(size_t) c];
                nmax = std::max(nmax, mc.seq_ns[(size_t) c]);
            }
            const int cmax = mc.cand ? 2048 : 0;
            const int ncols = mc.cand ? cmax * blk : nmax;
            std::vector<uint8_t*> dks((size_t) nconv, nullptr);
            for (int c = 0; c < nconv; ++c) {
                const int cn = mc.seq_ns[(size_t) c];
                std::vector<uint8_t> keys((size_t) cn * RB);
                for (int p = 0; p < cn; ++p) {
                    uint8_t* row = keys.data() + (size_t) p * RB;
                    for (int b = 0; b < HD / 2; ++b) row[b] = (uint8_t) (code(rng) | (code(rng) << 4));
                    for (int b = 0; b < HD / 32; ++b) row[HD / 2 + b] = (uint8_t) cbyte(rng);
                }
                cudaMalloc(&dks[(size_t) c], keys.size());
                cudaMemcpy(dks[(size_t) c], keys.data(), keys.size(), cudaMemcpyHostToDevice);
            }
            std::vector<float> q((size_t) T * H * HD), w((size_t) T * 64);
            for (size_t i = 0; i < q.size(); i += 32) {
                const float sc = std::ldexp(1.0f, sexp(rng));
                for (int j = 0; j < 32; ++j) q[i + j] = fp4h((unsigned) code(rng)) * sc;
            }
            for (float& x : w) x = nd(rng) * 0.1f;
            Rows lim{};
            KeyRows krows{};
            std::vector<int> cand;
            if (mc.cand) cand.resize((size_t) T * cmax, 0);
            for (int c = 0, r0 = 0; c < nconv; ++c) {
                const int rn = mc.run_lens[(size_t) c];
                const int cn = mc.seq_ns[(size_t) c];
                const int nb = (cn + blk - 1) / blk;
                std::uniform_int_distribution<int> bd(0, nb - 1);
                for (int j = 0; j < rn; ++j) {
                    const int t = r0 + j;
                    krows.p[t] = dks[(size_t) c];
                    lim.n[t] = cn - (rn - 1 - j) * 19;
                    lim.k[t] = mc.cand ? (cmax - t * 2) : std::min(k, lim.n[t]);
                    if (mc.cand) {
                        for (int b = 0; b < cmax; ++b) cand[(size_t) t * cmax + b] = bd(rng);
                    }
                }
                r0 += rn;
            }
            float *dq = nullptr, *dw = nullptr, *om = nullptr, *or_opt = nullptr, *or_fp32 = nullptr;
            int* dc = nullptr;
            cudaMalloc(&dq, q.size() * 4);
            cudaMalloc(&dw, w.size() * 4);
            cudaMalloc(&om, (size_t) T * ncols * 4);
            cudaMalloc(&or_opt, (size_t) T * ncols * 4);
            cudaMalloc(&or_fp32, (size_t) T * ncols * 4);
            cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
            if (mc.cand) {
                cudaMalloc(&dc, cand.size() * 4);
                cudaMemcpy(dc, cand.data(), cand.size() * 4, cudaMemcpyHostToDevice);
            }
            const bool dispatched =
                index_score_rows(dq, dw, krows, H, HD, T, ncols, dc, cmax, mc.cand ? blk : 1, lim, om, ncols, nullptr,
                                 kKvFp4p, true);
            if (!dispatched) {
                std::fprintf(stderr, "index_score_rows refused valid T=%d cand=%d case\n", T, mc.cand ? 1 : 0);
                ++fails;
            } else {
                for (int c = 0, r0 = 0; c < nconv; ++c) {
                    const int rn = mc.run_lens[(size_t) c];
                    Rows rsub{};
                    for (int j = 0; j < rn; ++j) {
                        rsub.n[j] = lim.n[r0 + j];
                        rsub.k[j] = lim.k[r0 + j];
                    }
                    const int rcols = mc.cand ? cmax * blk : mc.seq_ns[(size_t) c];
                    index_score(dq + (size_t) r0 * H * HD, dw + (size_t) r0 * 64, dks[(size_t) c], H, HD, rn, rcols,
                                mc.cand ? dc + (size_t) r0 * cmax : nullptr, cmax, mc.cand ? blk : 1, rsub,
                                or_opt + (size_t) r0 * ncols, ncols, nullptr, kKvFp4p, true);
                    index_score(dq + (size_t) r0 * H * HD, dw + (size_t) r0 * 64, dks[(size_t) c], H, HD, rn, rcols,
                                mc.cand ? dc + (size_t) r0 * cmax : nullptr, cmax, mc.cand ? blk : 1, rsub,
                                or_fp32 + (size_t) r0 * ncols, ncols, nullptr, kKvFp4p, false);
                    r0 += rn;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    std::fprintf(stderr, "CUDA error in multi-row index_score_rows test\n");
                    return 1;
                }
                std::vector<float> hm((size_t) T * ncols), hopt(hm.size()), hfp(hm.size());
                cudaMemcpy(hm.data(), om, hm.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hopt.data(), or_opt, hopt.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hfp.data(), or_fp32, hfp.size() * 4, cudaMemcpyDeviceToHost);
                bool masks = true;
                double worst_opt = 0.0, worst_fp = 0.0;
                int min_ov = k;
                for (int c = 0, r0 = 0; c < nconv; ++c) {
                    const int rn = mc.run_lens[(size_t) c];
                    const int rcols = mc.cand ? cmax * blk : mc.seq_ns[(size_t) c];
                    for (int j = 0; j < rn; ++j) {
                        const int t = r0 + j;
                        const float* xm = hm.data() + (size_t) t * ncols;
                        const float* xo = hopt.data() + (size_t) t * ncols;
                        const float* xf = hfp.data() + (size_t) t * ncols;
                        float mx = 0.0f;
                        for (int i = 0; i < rcols; ++i)
                            if (std::isfinite(xf[i])) mx = std::max(mx, std::fabs(xf[i]));
                        for (int i = 0; i < rcols; ++i) {
                            if (std::isfinite(xm[i]) && std::isfinite(xo[i]) && std::isfinite(xf[i])) {
                                worst_opt = std::max(worst_opt, std::fabs((double) xm[i] - (double) xo[i]) / std::max((double) mx, 1e-30));
                                worst_fp = std::max(worst_fp, std::fabs((double) xm[i] - (double) xf[i]) / std::max((double) mx, 1e-30));
                            } else if (!(xm[i] == -INFINITY && xo[i] == -INFINITY && xf[i] == -INFINITY)) {
                                masks = false;
                            }
                        }
                        if (!mc.cand) {
                            for (int i = rcols; i < ncols; ++i)
                                if (xm[i] != -INFINITY) masks = false;
                        }
                        std::vector<int> ia(rcols), ib(rcols);
                        for (int i = 0; i < rcols; ++i) ia[i] = ib[i] = i;
                        const int kk = std::min(k, rcols);
                        std::partial_sort(ia.begin(), ia.begin() + kk, ia.end(),
                                          [&](int u, int v) { return xm[u] > xm[v] || (xm[u] == xm[v] && u < v); });
                        std::partial_sort(ib.begin(), ib.begin() + kk, ib.end(),
                                          [&](int u, int v) { return xo[u] > xo[v] || (xo[u] == xo[v] && u < v); });
                        std::sort(ia.begin(), ia.begin() + kk);
                        std::sort(ib.begin(), ib.begin() + kk);
                        std::vector<int> both;
                        std::set_intersection(ia.begin(), ia.begin() + kk, ib.begin(), ib.begin() + kk,
                                              std::back_inserter(both));
                        min_ov = std::min(min_ov, (int) both.size());
                    }
                    r0 += rn;
                }
                const bool mok = masks && worst_opt < 1e-6 && worst_fp < 2e-5 && min_ov == k;
                std::printf("multi_rows T=%2d convs=%d%s rel_opt=%.3e rel_fp32=%.3e top%d=%d/%d %s\n",
                            T, nconv, mc.cand ? " cand" : "", worst_opt, worst_fp, k, min_ov, k,
                            mok ? "PASS" : "FAIL");
                fails += !mok;
            }
            for (uint8_t* p : dks) cudaFree(p);
            cudaFree(dq);
            cudaFree(dw);
            cudaFree(om);
            cudaFree(or_opt);
            cudaFree(or_fp32);
            if (dc) cudaFree(dc);
        }
    }
    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
