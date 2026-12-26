// tests/ds4_eplb_test.cpp - unit tests for DS4_EP load-balanced and co-activation-aware placement.
#include "ds4_eplb.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace maya::ds4;

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

int main() {
    // 1. Skewed Zipf profile without trace: Weighted LPT beats RoundRobin rank-0 bias.
    {
        const int ne = 256, nv = 240, nm = 4;
        const int cap[4] = {60, 60, 60, 60};
        const double ew[4] = {0.25, 0.25, 0.25, 0.25};
        std::vector<double> w(ne);
        std::vector<int> order(ne);
        for (int e = 0; e < ne; ++e) {
            w[e] = 1000.0 / std::pow((double) (e + 1), 0.75);
            order[e] = e;
        }
        auto rr = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), nullptr, EpPolicy::RoundRobin);
        auto wt = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), nullptr, EpPolicy::Weighted);
        std::printf("zipf weighted imbalance: rr=%.4f weighted=%.4f\n", rr.weighted_imbalance, wt.weighted_imbalance);
        check(rr.weighted_imbalance > 1.05, "RR has measurable rank-0 skew on Zipf weights");
        check(wt.weighted_imbalance < 1.02, "Weighted LPT achieves <2% load skew on realistic Zipf weights");
        check(wt.weighted_imbalance < rr.weighted_imbalance, "Weighted strictly beats RR");
        int cnt[4] = {};
        for (int e = 0; e < ne; ++e) {
            if (e < nv) {
                check(wt.owner[e] >= 0 && wt.owner[e] < nm, "resident expert assigned valid owner");
                ++cnt[wt.owner[e]];
            } else {
                check(wt.owner[e] == -1 && wt.lslot[e] == -1, "non-resident expert stays uncached");
            }
        }
        for (int m = 0; m < nm; ++m) check(cnt[m] <= cap[m], "respects per-member slot capacity");
    }

    // 2. Correlated co-activation trace: BatchGreedy separates co-firing expert clusters across GPUs.
    {
        const int ne = 64, nv = 64, nm = 4;
        const int cap[4] = {16, 16, 16, 16};
        const double ew[4] = {0.25, 0.25, 0.25, 0.25};
        std::vector<int> order(ne);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> w(ne, 100.0);

        // Build 400 steps where 8 clusters of 8 experts always co-fire together.
        // RoundRobin puts {0,4} on rank 0, {1,5} on rank 1, etc. -> 2 per rank (actually balanced for mod-4),
        // so construct adversarial co-firing pairs: {0, 4, 8, 12} co-fire together!
        EpTraceLayer tr;
        tr.steps_of.resize(ne);
        for (int s = 0; s < 400; ++s) {
            const int blk = s % 8;
            // Experts spaced by 4 all land on the SAME rank under RoundRobin!
            const int base = (blk < 4) ? blk : (32 + (blk - 4));
            for (int j = 0; j < 4; ++j) {
                const int e = (base + j * 4) % ne;
                tr.steps_of[e].push_back({s, 1.0f});
            }
            ++tr.n_steps;
        }
        auto rr = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), &tr, EpPolicy::RoundRobin);
        auto bg = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), &tr, EpPolicy::BatchGreedy);
        check(rr.step_imbalance > 3.5, "RR suffers near-4x straggler pileup on mod-4 co-firing experts");
        check(bg.step_imbalance < 1.05, "BatchGreedy spreads co-firing experts evenly across all 4 GPUs");
    }

    // 3. Asymmetric weights (28, 28, 28, 16) + trace round-trip I/O.
    {
        const int ne = 128, nv = 100, nm = 4;
        const int cap[4] = {28, 28, 28, 16};
        const double ew[4] = {28.0, 28.0, 28.0, 16.0};
        std::vector<int> order(ne);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> w(ne, 0.0);

        const char* tmp = "/tmp/ds4_eplb_test.eptr";
        std::FILE* fp = std::fopen(tmp, "wb");
        check(fp != nullptr, "create temp trace file");
        const char magic[4] = {'E', 'P', 'T', 'R'};
        const uint32_t hdr[3] = {1u, 2u, (uint32_t) ne};
        std::fwrite(magic, 1, 4, fp);
        std::fwrite(hdr, sizeof(uint32_t), 3, fp);
        std::mt19937 rng(12345);
        // Generate correlated Zipf-ish steps across 2 layers.
        for (int s = 0; s < 500; ++s) {
            const int topic = s % 10;
            for (int il = 0; il < 2; ++il) {
                uint16_t rh[2] = {(uint16_t) il, 8};
                uint16_t ids[8];
                for (int k = 0; k < 8; ++k) {
                    int e = (topic * 10 + (int) (rng() % 16)) % ne;
                    ids[k] = (uint16_t) e;
                    if (il == 0) w[e] += 1.0;
                }
                std::fwrite(rh, sizeof(uint16_t), 2, fp);
                std::fwrite(ids, sizeof(uint16_t), 8, fp);
            }
        }
        std::fclose(fp);

        EpTrace loaded;
        std::string err;
        check(load_ep_trace(tmp, 2, ne, loaded, err), "load_ep_trace succeeds");
        std::remove(tmp);
        check(loaded.layers[0].n_steps == 500 && loaded.layers[1].n_steps == 500, "loaded expected step count");

        std::sort(order.begin(), order.end(), [&](int a, int b) { return w[a] > w[b]; });
        auto rr = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), &loaded.layers[0], EpPolicy::RoundRobin);
        auto wt = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), &loaded.layers[0], EpPolicy::Weighted);
        auto bg = plan_ep_layer(ne, nv, nm, cap, ew, order.data(), w.data(), &loaded.layers[0], EpPolicy::BatchGreedy);
        std::printf("asymmetric trace imbalance: rr=%.3f weighted=%.3f batch_greedy=%.3f\n",
                    rr.step_imbalance, wt.step_imbalance, bg.step_imbalance);
        check(bg.step_imbalance < rr.step_imbalance, "BatchGreedy strictly improves step imbalance over RR");
        check(bg.step_imbalance <= wt.step_imbalance, "BatchGreedy improves or ties Weighted on correlated steps");
    }

    if (g_fail) return 1;
    std::printf("ds4_eplb_test: ok\n");
    return 0;
}
