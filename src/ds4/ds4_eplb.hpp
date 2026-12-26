// src/ds4/ds4_eplb.hpp - load-balanced and co-activation-aware expert placement for DS4_EP=1.
//
// Replaces unweighted slot-count round-robin with:
//   - Weighted LPT greedy when only per-expert profile counts are available, minimizing
//     (load[m] + w[e]) / ew[m] across members m = 0..nm-1 (eliminating systematic rank-0 bias).
//   - Sparse co-activation batch-greedy (modeled on DeepInfer's eplb_batch_greedy, generalized for
//     asymmetric member weights ew[m]) when a per-step routing trace is provided via DS4_EP_TRACE,
//     minimizing sum_s max_m (load[m][s] / ew[m]) over the recorded routing steps.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

enum class EpPolicy {
    Auto,
    RoundRobin,
    Weighted,
    BatchGreedy,
};

struct EpTraceLayer {
    int n_steps = 0;
    // steps_of[e] holds (step_idx, count) for steps where expert e was routed.
    std::vector<std::vector<std::pair<int, float>>> steps_of;
};

struct EpTrace {
    int n_layers = 0;
    int n_exp = 0;
    std::vector<EpTraceLayer> layers;
};

struct EpPlanResult {
    std::vector<int8_t> owner;   // [n_exp]: owning member 0..nm-1, or -1 if uncached
    std::vector<int> lslot;      // [n_exp]: local VRAM slot on owner[e], or -1
    double weighted_imbalance = 1.0;
    double step_imbalance = 0.0;   // > 0 when trace has steps; 1.0 is ideal
};

inline EpPolicy parse_ep_policy(const char* s) {
    if (s == nullptr || !*s) return EpPolicy::Auto;
    if (std::strcmp(s, "rr") == 0 || std::strcmp(s, "round_robin") == 0) return EpPolicy::RoundRobin;
    if (std::strcmp(s, "weighted") == 0 || std::strcmp(s, "lpt") == 0) return EpPolicy::Weighted;
    if (std::strcmp(s, "batch_greedy") == 0 || std::strcmp(s, "eplb") == 0) return EpPolicy::BatchGreedy;
    return EpPolicy::Auto;
}

inline const char* ep_policy_name(EpPolicy p) {
    switch (p) {
        case EpPolicy::RoundRobin: return "rr";
        case EpPolicy::Weighted: return "weighted";
        case EpPolicy::BatchGreedy: return "batch_greedy";
        case EpPolicy::Auto: return "auto";
    }
    return "auto";
}

// Binary trace format ("EPTR" v1):
//   Header:  char magic[4] = {'E','P','T','R'}, uint32_t ver = 1, uint32_t n_layers, uint32_t n_exp
//   Records: uint16_t layer_id, uint16_t k_exp, uint16_t exp_ids[k_exp]
inline bool load_ep_trace(const char* path, int expected_layers, int expected_exp, EpTrace& out, std::string& err) {
    out = EpTrace{};
    if (path == nullptr || !*path) {
        err = "empty trace path";
        return false;
    }
    std::FILE* fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        err = std::string("cannot open EP trace: ") + path;
        return false;
    }
    char magic[4] = {};
    uint32_t hdr[3] = {};
    if (std::fread(magic, 1, 4, fp) != 4 || std::fread(hdr, sizeof(uint32_t), 3, fp) != 3) {
        std::fclose(fp);
        err = std::string("truncated EP trace header: ") + path;
        return false;
    }
    if (std::memcmp(magic, "EPTR", 4) != 0 || hdr[0] != 1u) {
        std::fclose(fp);
        err = std::string("invalid EP trace magic/version: ") + path;
        return false;
    }
    const int nl = (int) hdr[1];
    const int ne = (int) hdr[2];
    if (nl <= 0 || ne <= 0 || (expected_layers > 0 && nl != expected_layers) || (expected_exp > 0 && ne != expected_exp)) {
        std::fclose(fp);
        err = "EP trace geometry mismatch (" + std::to_string(nl) + "x" + std::to_string(ne) + ")";
        return false;
    }
    out.n_layers = nl;
    out.n_exp = ne;
    out.layers.resize((size_t) nl);
    for (int il = 0; il < nl; ++il) out.layers[(size_t) il].steps_of.resize((size_t) ne);

    uint16_t rec_hdr[2] = {};
    std::vector<uint16_t> ids;
    while (std::fread(rec_hdr, sizeof(uint16_t), 2, fp) == 2) {
        const int il = (int) rec_hdr[0];
        const int k = (int) rec_hdr[1];
        if (k <= 0 || k > 128) break;
        ids.resize((size_t) k);
        if (std::fread(ids.data(), sizeof(uint16_t), (size_t) k, fp) != (size_t) k) break;
        if (il < 0 || il >= nl) continue;
        EpTraceLayer& tl = out.layers[(size_t) il];
        const int s = tl.n_steps++;
        for (int i = 0; i < k; ++i) {
            const int e = (int) ids[(size_t) i];
            if (e < 0 || e >= ne) continue;
            auto& vec = tl.steps_of[(size_t) e];
            if (!vec.empty() && vec.back().first == s) vec.back().second += 1.0f;
            else vec.push_back({s, 1.0f});
        }
    }
    std::fclose(fp);
    return true;
}

inline double eval_ep_step_imbalance(int n_exp, int nm, const double* ew_norm, const int8_t* owner,
                                     const EpTraceLayer& trace) {
    if (trace.n_steps <= 0 || nm <= 0) return 0.0;
    const int S = trace.n_steps;
    std::vector<float> load((size_t) nm * (size_t) S, 0.0f);
    std::vector<float> tot((size_t) S, 0.0f);
    for (int e = 0; e < n_exp; ++e) {
        const int m = (int) owner[e];
        if (m < 0 || m >= nm || ew_norm[m] <= 0.0) continue;
        float* lm = load.data() + (size_t) m * (size_t) S;
        for (const auto& [s, c] : trace.steps_of[(size_t) e]) {
            lm[s] += c;
            tot[(size_t) s] += c;
        }
    }
    double peak_sum = 0.0, tot_sum = 0.0;
    for (int s = 0; s < S; ++s) {
        if (tot[(size_t) s] <= 0.0f) continue;
        double pk = 0.0;
        for (int m = 0; m < nm; ++m) {
            if (ew_norm[m] <= 0.0) continue;
            const double v = (double) load[(size_t) m * (size_t) S + (size_t) s] / ew_norm[m];
            if (v > pk) pk = v;
        }
        peak_sum += pk;
        tot_sum += (double) tot[(size_t) s];
    }
    return tot_sum > 0.0 ? peak_sum / tot_sum : 0.0;
}

inline EpPlanResult plan_ep_layer(int n_exp, int n_vram, int nm, const int* cap_m, const double* ew_in,
                                  const int* order, const double* weights, const EpTraceLayer* trace,
                                  EpPolicy policy = EpPolicy::Auto) {
    EpPlanResult res;
    res.owner.assign((size_t) n_exp, (int8_t) -1);
    res.lslot.assign((size_t) n_exp, -1);
    if (n_exp <= 0 || n_vram <= 0 || nm <= 0) return res;
    n_vram = std::min(n_vram, n_exp);

    // Normalize active member weights so sum_{m: cap_m[m]>0} ew[m] == 1.
    std::vector<double> ew((size_t) nm, 0.0);
    double ew_sum = 0.0;
    for (int m = 0; m < nm; ++m) {
        if (cap_m[m] > 0 && ew_in[m] > 0.0) {
            ew[(size_t) m] = ew_in[m];
            ew_sum += ew_in[m];
        }
    }
    if (ew_sum <= 0.0) return res;
    for (double& v : ew) v /= ew_sum;

    const bool has_trace = trace != nullptr && trace->n_steps > 0 && (int) trace->steps_of.size() == n_exp;
    EpPolicy eff = policy;
    if (eff == EpPolicy::Auto) eff = has_trace ? EpPolicy::BatchGreedy : EpPolicy::Weighted;
    if (eff == EpPolicy::BatchGreedy && !has_trace) eff = EpPolicy::Weighted;

    // Scalar expert weights (fallback to uniform 1.0 when profile is all zeros).
    std::vector<double> w((size_t) n_exp, 1.0);
    if (weights != nullptr) {
        double wsum = 0.0;
        for (int i = 0; i < n_vram; ++i) wsum += std::max(0.0, weights[order[i]]);
        if (wsum > 0.0) {
            for (int e = 0; e < n_exp; ++e) w[(size_t) e] = std::max(0.0, weights[e]);
        }
    }

    std::vector<int> assigned((size_t) nm, 0);
    std::vector<double> total_load((size_t) nm, 0.0);

    if (eff == EpPolicy::RoundRobin) {
        for (int i = 0; i < n_vram; ++i) {
            const int e = order[i];
            int best_m = -1;
            double best_r = std::numeric_limits<double>::infinity();
            for (int m = 0; m < nm; ++m) {
                if (assigned[(size_t) m] >= cap_m[m] || ew[(size_t) m] <= 0.0) continue;
                const double r = (double) (assigned[(size_t) m] + 1) / ew[(size_t) m];
                if (r < best_r) {
                    best_r = r;
                    best_m = m;
                }
            }
            if (best_m < 0) break;
            res.owner[(size_t) e] = (int8_t) best_m;
            res.lslot[(size_t) e] = assigned[(size_t) best_m]++;
            total_load[(size_t) best_m] += w[(size_t) e];
        }
    } else if (eff == EpPolicy::Weighted) {
        // Place the exact VRAM resident set order[0..n_vram-1] in descending weight order (LPT greedy).
        std::vector<int> place_order(order, order + n_vram);
        std::stable_sort(place_order.begin(), place_order.end(), [&](int a, int b) {
            return w[(size_t) a] > w[(size_t) b];
        });
        for (int e : place_order) {
            int best_m = -1;
            double best_score = std::numeric_limits<double>::infinity();
            double best_occ = std::numeric_limits<double>::infinity();
            for (int m = 0; m < nm; ++m) {
                if (assigned[(size_t) m] >= cap_m[m] || ew[(size_t) m] <= 0.0) continue;
                const double sc = (total_load[(size_t) m] + w[(size_t) e]) / ew[(size_t) m];
                const double occ = (double) (assigned[(size_t) m] + 1) / ew[(size_t) m];
                if (sc < best_score - 1e-12 || (std::fabs(sc - best_score) <= 1e-12 && occ < best_occ)) {
                    best_score = sc;
                    best_occ = occ;
                    best_m = m;
                }
            }
            if (best_m < 0) break;
            res.owner[(size_t) e] = (int8_t) best_m;
            res.lslot[(size_t) e] = assigned[(size_t) best_m]++;
            total_load[(size_t) best_m] += w[(size_t) e];
        }
    } else {
        // BatchGreedy: co-activation-aware packing minimizing sum_s max_m (load[m][s] / ew[m]).
        const int S = trace->n_steps;
        std::vector<double> trace_sum((size_t) n_exp, 0.0);
        for (int i = 0; i < n_vram; ++i) {
            const int e = order[i];
            double s = 0.0;
            for (const auto& [st, c] : trace->steps_of[(size_t) e]) {
                (void) st;
                s += (double) c;
            }
            trace_sum[(size_t) e] = s;
        }
        // Keep the exact resident set order[0..n_vram-1], sorted by trace load descending (tie-break by profile).
        std::vector<int> place_order(order, order + n_vram);
        std::stable_sort(place_order.begin(), place_order.end(), [&](int a, int b) {
            if (trace_sum[(size_t) a] != trace_sum[(size_t) b]) return trace_sum[(size_t) a] > trace_sum[(size_t) b];
            return w[(size_t) a] > w[(size_t) b];
        });

        std::vector<float> load_ms((size_t) nm * (size_t) S, 0.0f);
        std::vector<float> peak((size_t) S, 0.0f);
        for (int e : place_order) {
            const auto& sp = trace->steps_of[(size_t) e];
            int best_m = -1;
            double best_delta = std::numeric_limits<double>::infinity();
            double best_wscore = std::numeric_limits<double>::infinity();
            double best_occ = std::numeric_limits<double>::infinity();
            for (int m = 0; m < nm; ++m) {
                if (assigned[(size_t) m] >= cap_m[m] || ew[(size_t) m] <= 0.0) continue;
                const double inv_ew = 1.0 / ew[(size_t) m];
                const float* lm = load_ms.data() + (size_t) m * (size_t) S;
                double delta = 0.0;
                for (const auto& [s, c] : sp) {
                    const double nl = ((double) lm[s] + (double) c) * inv_ew;
                    const double pk = (double) peak[(size_t) s];
                    if (nl > pk) delta += nl - pk;
                }
                const double wsc = (total_load[(size_t) m] + w[(size_t) e]) * inv_ew;
                const double occ = (double) (assigned[(size_t) m] + 1) * inv_ew;
                bool better = false;
                if (delta < best_delta - 1e-7) {
                    better = true;
                } else if (std::fabs(delta - best_delta) <= 1e-7) {
                    if (wsc < best_wscore - 1e-12 || (std::fabs(wsc - best_wscore) <= 1e-12 && occ < best_occ))
                        better = true;
                }
                if (better) {
                    best_delta = delta;
                    best_wscore = wsc;
                    best_occ = occ;
                    best_m = m;
                }
            }
            if (best_m < 0) break;
            res.owner[(size_t) e] = (int8_t) best_m;
            res.lslot[(size_t) e] = assigned[(size_t) best_m]++;
            total_load[(size_t) best_m] += w[(size_t) e];
            float* lm = load_ms.data() + (size_t) best_m * (size_t) S;
            const double inv_ew = 1.0 / ew[(size_t) best_m];
            for (const auto& [s, c] : sp) {
                lm[s] += c;
                const float nl = (float) ((double) lm[s] * inv_ew);
                if (nl > peak[(size_t) s]) peak[(size_t) s] = nl;
            }
        }
    }

    double tot_w = 0.0, max_norm = 0.0;
    for (int m = 0; m < nm; ++m) {
        if (ew[(size_t) m] <= 0.0) continue;
        tot_w += total_load[(size_t) m];
        max_norm = std::max(max_norm, total_load[(size_t) m] / ew[(size_t) m]);
    }
    res.weighted_imbalance = tot_w > 0.0 ? max_norm / tot_w : 1.0;
    if (has_trace) res.step_imbalance = eval_ep_step_imbalance(n_exp, nm, ew.data(), res.owner.data(), *trace);
    return res;
}

}  // namespace maya::ds4
