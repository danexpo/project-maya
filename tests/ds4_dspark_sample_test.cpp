// tests/ds4_dspark_sample_test.cpp - DS4_DSPARK_SAMPLE=1's speculative sampling is exact, and the multi-draft record
// (ds4_draft_q.hpp) tells whose q a verified draft carries.  CPU only, one file, no GPU:
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/ds4_dspark_sample_test.cpp -o /tmp/test_dspark_sample
//
// The rule is src/kernels/cuda/sampler.cu's (MODE 1 draws the draft from q, MODE 2 judges it), here on the host and in
// the same operations: the kept list (top_k to at most 64, top_p over the raw logits, min_p, then the temperature's
// softmax, in double), the draw, `u * q(d) < p(d)` to keep a draft, else a draw from max(0, p - q) over p's list (the
// plain draw when that is all zero), and the plain draw for a draft q does not hold.  The checks:
//   1. the output of one row is distributed as p - exactly (the sum over every draft of q(d) times its outcome, in
//      double) and by Monte Carlo through the rule itself - for q at the request's temperature, at 0.7x and 1.3x of it
//      (DS4_DSPARK_QTEMP), for p cut by top_p < 1 (a draft outside p's list is never kept), and the edge cases: p == q,
//      disjoint lists, one token lists, q a point at the draft (the drafter's argmax), a draft q does not hold
//   2. a round of several drafts and the token after them (verify_multi's loop: the first rejection ends it, every
//      draft kept takes one more row) writes tokens distributed as the model's own draws - the joint law of a
//      sequence, over a chain whose rows depend on the token before
//   3. DraftQRec: a draft keeps its q only through the same chain, position and ids, once
// No NaN or division by zero anywhere on the way; every probability and every output is checked finite and in range.
#include "../src/ds4/ds4_draft_q.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using maya::ds4::DraftQRec;

namespace {

int g_fail = 0;
uint64_t g_case = 0;   // each check draws from a stream of its own: a result does not depend on the ones before it
// DS4_DSPARK_SAMPLE_TEST_SCALE=k: k times the draws (the default is what runs in a couple of seconds)
long test_scale() {
    const char* v = std::getenv("DS4_DSPARK_SAMPLE_TEST_SCALE");
    return v != nullptr && std::atol(v) > 0 ? std::atol(v) : 1;
}
#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
            ++g_fail;                                         \
        }                                                     \
    } while (0)

struct Kept {
    std::vector<int> ids;
    std::vector<double> p;
};

// sampler.cu's chain: the top k (<= 64) by logit, top_p over their raw softmax, min_p, then the temperature's softmax
Kept kept_list(const std::vector<float>& logits, float temperature, int top_k, float top_p, float min_p) {
    const int V = (int) logits.size();
    std::vector<int> ord((size_t) V);
    for (int i = 0; i < V; ++i) ord[(size_t) i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const int k = (top_k > 0 && top_k < 64) ? std::min(top_k, V) : std::min(64, V);
    int keep = k;
    const float mx = logits[(size_t) ord[0]];
    if (top_p < 1.0f) {
        double sum = 0.0;
        std::vector<double> e((size_t) k);
        for (int i = 0; i < k; ++i) sum += e[(size_t) i] = std::exp((double) logits[(size_t) ord[(size_t) i]] - (double) mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += e[(size_t) i] / sum;
            if (cum >= (double) top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (min_p > 0.0f) {
        const float thresh = mx + std::log(min_p);
        for (int i = 0; i < keep; ++i)
            if (logits[(size_t) ord[(size_t) i]] < thresh) {
                keep = i;
                break;
            }
    }
    const float inv_t = 1.0f / temperature;
    float smx = logits[(size_t) ord[0]] * inv_t;
    for (int i = 1; i < keep; ++i) smx = std::max(smx, logits[(size_t) ord[(size_t) i]] * inv_t);
    Kept q;
    double sum = 0.0;
    std::vector<double> e((size_t) keep);
    for (int i = 0; i < keep; ++i) sum += e[(size_t) i] = std::exp((double) (logits[(size_t) ord[(size_t) i]] * inv_t) - (double) smx);
    for (int i = 0; i < keep; ++i) {
        q.ids.push_back(ord[(size_t) i]);
        q.p.push_back(e[(size_t) i] / sum);
    }
    return q;
}

int draw(const Kept& l, float u) {   // the kernel's plain draw over a kept list
    double cum = 0.0;
    int pick = l.ids.back();
    for (size_t i = 0; i < l.ids.size(); ++i) {
        cum += l.p[i];
        if ((double) u < cum) {
            pick = l.ids[i];
            break;
        }
    }
    return pick;
}

double prob_of(const Kept& l, int id) {
    for (size_t i = 0; i < l.ids.size(); ++i)
        if (l.ids[i] == id) return l.p[i];
    return 0.0;
}

// MODE 2: the token for a row whose draft is d, q's list, p's list, the accept / residual / plain uniforms
int judge(const Kept& p, const Kept& q, int d, float u_accept, float u_resid, float u_plain) {
    const double pd = prob_of(p, d), qd = prob_of(q, d);
    if (qd <= 0.0) return draw(p, u_plain);                         // not a draft from q: the plain draw
    if ((double) u_accept * qd < pd) return d;                      // kept: probability min(1, p(d) / q(d))
    std::vector<double> r(p.ids.size());
    double z = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double x = p.p[i] - prob_of(q, p.ids[i]);
        z += r[i] = x > 0.0 ? x : 0.0;
    }
    if (!(z > 0.0)) return draw(p, u_resid);                        // p == q to the last bit
    double cum = 0.0;
    int pick = -1;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        if (r[i] <= 0.0) continue;
        pick = p.ids[i];
        cum += r[i] / z;
        if ((double) u_resid < cum) break;
    }
    return pick;
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed * 0x9e3779b97f4a7c15ull + 12345) {}
    float u() { return (float) (g() >> 40) * (1.0f / 16777216.0f); }   // [0, 1), 24 bits as the kernel's
};

void check_list(const Kept& l, const char* what) {
    double s = 0.0;
    for (double x : l.p) {
        CHECK(std::isfinite(x) && x >= 0.0 && x <= 1.0, "%s: probability %g", what, x);
        s += x;
    }
    CHECK(std::fabs(s - 1.0) < 1e-12, "%s: sums to %.15g", what, s);
}

// the exact law of the rule's output for a draft drawn from q: sum over d of q(d) * (kept at d, else the residual)
std::vector<double> exact_marginal(const Kept& p, const Kept& q, int V) {
    std::vector<double> m((size_t) V, 0.0);
    std::vector<double> r(p.ids.size());
    double z = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double x = p.p[i] - prob_of(q, p.ids[i]);
        z += r[i] = x > 0.0 ? x : 0.0;
    }
    for (size_t j = 0; j < q.ids.size(); ++j) {
        const int d = q.ids[j];
        const double qd = q.p[j], pd = prob_of(p, d);
        const double a = std::min(1.0, pd / qd);
        m[(size_t) d] += qd * a;
        if (a < 1.0) {
            CHECK(z > 0.0, "a rejection with no residual mass");
            for (size_t i = 0; i < p.ids.size(); ++i) m[(size_t) p.ids[i]] += qd * (1.0 - a) * r[i] / z;
        }
    }
    return m;
}

// one row by Monte Carlo through judge(): drafts drawn from q (or `fixed` if >= 0, a draft q may not hold)
void check_row(const char* what, const Kept& p, const Kept& q, int V, int fixed, long n, Rng& rng, bool quiet = false) {
    rng = Rng(++g_case);
    n *= test_scale();
    check_list(p, what);
    check_list(q, what);
    std::vector<long> cnt((size_t) V, 0);
    for (long i = 0; i < n; ++i) {
        const int d = fixed >= 0 ? fixed : draw(q, rng.u());
        const int t = judge(p, q, d, rng.u(), rng.u(), rng.u());
        CHECK(t >= 0 && t < V, "%s: token %d", what, t);
        if (t < 0 || t >= V) return;
        ++cnt[(size_t) t];
    }
    std::vector<double> want((size_t) V, 0.0);
    for (size_t i = 0; i < p.ids.size(); ++i) want[(size_t) p.ids[i]] = p.p[i];
    double worst = 0.0;
    for (int x = 0; x < V; ++x) {
        const double f = (double) cnt[(size_t) x] / (double) n, w = want[(size_t) x];
        const double tol = 5.0 * std::sqrt(w * (1.0 - w) / (double) n) + 2e-5;
        worst = std::max(worst, std::fabs(f - w) / tol);
        CHECK(std::fabs(f - w) <= tol, "%s: token %d drawn %.6f, p %.6f (tolerance %.6f)", what, x, f, w, tol);
    }
    if (fixed < 0) {   // (a draft from q: the law is also exact in closed form)
        const std::vector<double> m = exact_marginal(p, q, V);
        for (int x = 0; x < V; ++x) CHECK(std::fabs(m[(size_t) x] - want[(size_t) x]) < 1e-12, "%s: exact law of token %d is %.15g, p %.15g", what, x, m[(size_t) x], want[(size_t) x]);
    }
    if (!quiet) std::printf("  %-52s ok (worst cell %.2f of its tolerance)\n", what, worst);
}

std::vector<float> rand_logits(int V, float scale, Rng& rng) {
    std::vector<float> l((size_t) V);
    for (float& x : l) x = (rng.u() * 2.0f - 1.0f) * scale;
    return l;
}

// ---- 2. a round: a chain whose row depends on the token before it
constexpr int kV = 5, kN = 3;

struct Chain {   // logits[prev][x]
    std::vector<std::vector<float>> t;
    Kept row(int prev, float temperature, int top_k, float top_p, float min_p) const {
        return kept_list(t[(size_t) prev], temperature, top_k, top_p, min_p);
    }
};

// verify_multi's loop for one conversation: n drafts d_i ~ q(.|d_{i-1}) (or the drafter's argmax), their rows p(.|prev),
// the first rejection ends the round with the residual's token, every draft kept takes the row after them
void round_tokens(const Chain& tgt, const Chain& drf, float tt, float tp, float qt, bool argmax, int prev, int n, Rng& rng,
                  std::vector<int>& out) {
    std::vector<int> d;
    std::vector<Kept> qs;
    int p0 = prev;
    for (int i = 0; i < n; ++i) {
        Kept q = drf.row(p0, qt, 0, 1.0f, 0.0f);
        if (argmax) {
            q.ids.assign(1, q.ids[0]);   // the drafter's argmax: q a point at the draft
            q.p.assign(1, 1.0);
        }
        const int x = draw(q, rng.u());
        qs.push_back(q);
        d.push_back(x);
        p0 = x;
    }
    int at = prev;
    for (int i = 0; i < n; ++i) {
        const Kept p = tgt.row(at, tt, 0, tp, 0.0f);
        const int t = judge(p, qs[(size_t) i], d[(size_t) i], rng.u(), rng.u(), rng.u());
        out.push_back(t);
        if (t != d[(size_t) i]) return;
        at = t;
    }
    out.push_back(draw(tgt.row(at, tt, 0, tp, 0.0f), rng.u()));
}

void check_round(const char* what, float tt, float tp, float qt, bool argmax, long rounds, Rng& rng) {
    rng = Rng(++g_case);
    rounds *= test_scale();
    Chain tgt, drf;
    tgt.t.assign(kV, {});
    drf.t.assign(kV, {});
    for (int i = 0; i < kV; ++i) {
        tgt.t[(size_t) i] = rand_logits(kV, 2.5f, rng);
        drf.t[(size_t) i] = rand_logits(kV, 2.5f, rng);
    }
    const int y = 0;
    std::vector<long> cnt((size_t) kV * kV * kV, 0);
    long got = 0;
    for (long r = 0; r < rounds; ++r) {   // the first 3 tokens written, over rounds that continue from the last one
        std::vector<int> w;
        int prev = y;
        while ((int) w.size() < 3) {
            std::vector<int> o;
            round_tokens(tgt, drf, tt, tp, qt, argmax, prev, kN, rng, o);
            for (int x : o) w.push_back(x);
            prev = w.back();
        }
        ++cnt[(size_t) ((w[0] * kV + w[1]) * kV + w[2])];
        ++got;
    }
    // Pearson's chi-square over the sequences, those expected fewer than 20 times pooled into one cell (its law is
    // chi-square's only where the counts are not tiny)
    double chi = 0.0, pool_e = 0.0, pool_o = 0.0;
    int cells = 0;
    for (int a = 0; a < kV; ++a)
        for (int b = 0; b < kV; ++b)
            for (int c = 0; c < kV; ++c) {
                const double w = prob_of(tgt.row(y, tt, 0, tp, 0.0f), a) * prob_of(tgt.row(a, tt, 0, tp, 0.0f), b) *
                                 prob_of(tgt.row(b, tt, 0, tp, 0.0f), c);
                const double e = w * (double) got, o = (double) cnt[(size_t) ((a * kV + b) * kV + c)];
                if (w == 0.0) {
                    CHECK(o == 0.0, "%s: a sequence of probability 0 was written %g times", what, o);
                    continue;
                }
                if (e < 20.0) {
                    pool_e += e;
                    pool_o += o;
                    continue;
                }
                chi += (o - e) * (o - e) / e;
                ++cells;
            }
    if (pool_e > 0.0) {
        chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
        ++cells;
    }
    const double lim = (double) (cells - 1) + 6.0 * std::sqrt(2.0 * (double) (cells - 1));
    CHECK(std::isfinite(chi) && chi < lim, "%s: chi-square %.1f over %d cells (limit %.1f)", what, chi, cells, lim);
    std::printf("  %-52s ok (chi-square %.1f, %d cells, limit %.1f)\n", what, chi, cells, lim);
}

// ---- 3. the record
void check_record() {
    const std::vector<int> ids = {7, 8, 9, 10, 11};
    DraftQRec r;
    CHECK(!r.take(100, 1.0f, 1.0f, 0, 0.0f, 5, 40, ids, 3), "an unarmed record said yes");
    r.arm(100, 1.0f, 0.95f, 64, 0.0f, 5, 40);
    r.ids = ids;
    CHECK(r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, std::vector<int>{7, 8, 9}, 3), "a prefix of the drafts is theirs");
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, ids, 5), "a record is used up by the asking");
    const auto fresh = [&] {
        r.arm(100, 1.0f, 0.95f, 64, 0.0f, 5, 40);
        r.ids = ids;
    };
    fresh();
    CHECK(!r.take(101, 1.0f, 0.95f, 64, 0.0f, 5, 40, ids, 5), "another position");
    fresh();
    CHECK(!r.take(100, 0.7f, 0.95f, 64, 0.0f, 5, 40, ids, 5), "another temperature");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.9f, 64, 0.0f, 5, 40, ids, 5), "another top_p");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 40, 0.0f, 5, 40, ids, 5), "another top_k");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.05f, 5, 40, ids, 5), "another min_p");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 6, 40, ids, 5), "another seed");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 41, ids, 5), "another counter");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, std::vector<int>{7, 8, 99, 10, 11}, 5), "a replaced draft");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, ids, 0), "no drafts");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, std::vector<int>{7, 8}, 3), "fewer drafts than asked");
    fresh();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, ids, 6), "more drafts than were drawn");
    fresh();
    r.clear();
    CHECK(!r.take(100, 1.0f, 0.95f, 64, 0.0f, 5, 40, ids, 5), "a cleared record");
    // a mixed round: one sampled conversation, one greedy (never armed), one whose counter moved on
    DraftQRec a, b, c;
    a.arm(10, 1.0f, 1.0f, 0, 0.0f, 1, 0);
    a.ids = ids;
    c.arm(30, 1.0f, 1.0f, 0, 0.0f, 3, 7);
    c.ids = ids;
    CHECK(a.take(10, 1.0f, 1.0f, 0, 0.0f, 1, 0, ids, 5), "the sampled conversation keeps its q");
    CHECK(!b.take(20, 0.0f, 1.0f, 0, 0.0f, 2, 0, ids, 5), "the greedy conversation has none");
    CHECK(!c.take(30, 1.0f, 1.0f, 0, 0.0f, 3, 9, ids, 5), "the conversation whose counter moved on has none");
    std::printf("  %-52s ok\n", "the multi-draft record");
}

// Joint block verification (Sun et al., ICLR 2025): host mirror of sampler_block_verify_kernel.
void check_block_verify(Rng& rng) {
    // 1. Exhaustive exact enumeration over a 3-token Markov chain (kV=3, n=3) proving < 1e-12 joint error
    //    AND strictly higher expected committed tokens than token-wise verification.
    constexpr int BV = 3, BN = 3;
    Chain tgt, drf;
    tgt.t.resize(BV);
    drf.t.resize(BV);
    for (int s = 0; s < BV; ++s) {
        tgt.t[(size_t) s] = rand_logits(BV, 1.8f, rng);
        drf.t[(size_t) s] = rand_logits(BV, 1.8f, rng);
    }
    const int prev0 = 0;
    // Exact target joint distribution of the first 3 emitted tokens (x0, x1, x2)
    double exact_joint[BV][BV][BV] = {};
    for (int x0 = 0; x0 < BV; ++x0) {
        const Kept p0 = tgt.row(prev0, 1.0f, 0, 1.0f, 0.0f);
        const Kept p1 = tgt.row(x0, 1.0f, 0, 1.0f, 0.0f);
        for (int x1 = 0; x1 < BV; ++x1) {
            const Kept p2 = tgt.row(x1, 1.0f, 0, 1.0f, 0.0f);
            for (int x2 = 0; x2 < BV; ++x2)
                exact_joint[x0][x1][x2] = prob_of(p0, x0) * prob_of(p1, x1) * prob_of(p2, x2);
        }
    }
    // Exact distribution of the first 3 tokens when round 1 uses joint block verification (n=3)
    // and any remaining tokens up to length 3 are completed from the exact target chain.
    double block_joint[BV][BV][BV] = {};
    double e_tok_block = 0.0, e_tok_wise = 0.0;
    const Kept q0 = drf.row(prev0, 1.0f, 0, 1.0f, 0.0f);
    const Kept p0 = tgt.row(prev0, 1.0f, 0, 1.0f, 0.0f);
    for (int d0 = 0; d0 < BV; ++d0) {
        const Kept q1 = drf.row(d0, 1.0f, 0, 1.0f, 0.0f);
        const Kept p1 = tgt.row(d0, 1.0f, 0, 1.0f, 0.0f);
        for (int d1 = 0; d1 < BV; ++d1) {
            const Kept q2 = drf.row(d1, 1.0f, 0, 1.0f, 0.0f);
            const Kept p2 = tgt.row(d1, 1.0f, 0, 1.0f, 0.0f);
            for (int d2 = 0; d2 < BV; ++d2) {
                const double wq = prob_of(q0, d0) * prob_of(q1, d1) * prob_of(q2, d2);
                const Kept ps[BN] = {p0, p1, p2};
                const Kept qs[BN] = {q0, q1, q2};
                const int ds[BN] = {d0, d1, d2};
                double r[BN + 1];
                r[0] = 1.0;
                for (int i = 0; i < BN; ++i)
                    r[i + 1] = std::min(1.0, r[i] * (prob_of(ps[i], ds[i]) / prob_of(qs[i], ds[i])));
                // Token-wise expected tokens for this draft sequence:
                const double a0 = std::min(1.0, prob_of(p0, d0) / prob_of(q0, d0));
                const double a1 = std::min(1.0, prob_of(p1, d1) / prob_of(q1, d1));
                const double a2 = std::min(1.0, prob_of(p2, d2) / prob_of(q2, d2));
                e_tok_wise += wq * (1.0 + a0 + a0 * a1 + a0 * a1 * a2);

                // Backward block probabilities P(m = i | d0, d1, d2)
                double pm[BN + 1] = {};
                double rem = 1.0;
                for (int i = BN; i >= 1; --i) {
                    double hi = 0.0;
                    if (i == BN) {
                        hi = r[BN];
                    } else {
                        double z = 0.0;
                        for (int x = 0; x < BV; ++x) z += std::max(0.0, r[i] * prob_of(ps[i], x) - prob_of(qs[i], x));
                        const double denom = z + (1.0 - r[i]);
                        hi = (denom > 0.0 && z > 0.0) ? (z / denom) : 0.0;
                    }
                    pm[i] = rem * hi;
                    rem *= (1.0 - hi);
                }
                pm[0] = rem;
                for (int m = 0; m <= BN; ++m) e_tok_block += wq * pm[m] * (double) (m + 1);

                // Accumulate exact 3-token marginal for each outcome m = 0..3
                // m = 3: emitted (d0, d1, d2, bonus) -> first 3 are (d0, d1, d2)
                block_joint[d0][d1][d2] += wq * pm[3];
                // m = 2: emitted (d0, d1, y2)
                {
                    double z = 0.0, res[BV] = {};
                    for (int x = 0; x < BV; ++x) z += res[x] = std::max(0.0, r[2] * prob_of(p2, x) - prob_of(q2, x));
                    if (z > 0.0)
                        for (int y2 = 0; y2 < BV; ++y2) block_joint[d0][d1][y2] += wq * pm[2] * (res[y2] / z);
                }
                // m = 1: emitted (d0, y1), then y2 ~ p(.|y1)
                {
                    double z = 0.0, res[BV] = {};
                    for (int x = 0; x < BV; ++x) z += res[x] = std::max(0.0, r[1] * prob_of(p1, x) - prob_of(q1, x));
                    if (z > 0.0)
                        for (int y1 = 0; y1 < BV; ++y1) {
                            const Kept p2y = tgt.row(y1, 1.0f, 0, 1.0f, 0.0f);
                            for (int y2 = 0; y2 < BV; ++y2)
                                block_joint[d0][y1][y2] += wq * pm[1] * (res[y1] / z) * prob_of(p2y, y2);
                        }
                }
                // m = 0: emitted (y0), then y1 ~ p(.|y0), y2 ~ p(.|y1)
                {
                    double z = 0.0, res[BV] = {};
                    for (int x = 0; x < BV; ++x) z += res[x] = std::max(0.0, prob_of(p0, x) - prob_of(q0, x));
                    if (z > 0.0)
                        for (int y0 = 0; y0 < BV; ++y0) {
                            const Kept p1y = tgt.row(y0, 1.0f, 0, 1.0f, 0.0f);
                            for (int y1 = 0; y1 < BV; ++y1) {
                                const Kept p2y = tgt.row(y1, 1.0f, 0, 1.0f, 0.0f);
                                for (int y2 = 0; y2 < BV; ++y2)
                                    block_joint[y0][y1][y2] +=
                                        wq * pm[0] * (res[y0] / z) * prob_of(p1y, y1) * prob_of(p2y, y2);
                            }
                        }
                }
            }
        }
    }
    double max_err = 0.0;
    for (int a = 0; a < BV; ++a)
        for (int b = 0; b < BV; ++b)
            for (int c = 0; c < BV; ++c) max_err = std::max(max_err, std::fabs(block_joint[a][b][c] - exact_joint[a][b][c]));
    CHECK(max_err < 1e-12, "joint block verify 3-token exact law error %.3e", max_err);
    CHECK(e_tok_block >= e_tok_wise + 1e-6, "joint block verify E[tok]=%.6f should beat token-wise %.6f", e_tok_block,
          e_tok_wise);
    std::printf("  %-52s ok (max_err=%.2e, E[tok] %.4f vs %.4f)\n", "joint block verify (exact 3-token law)", max_err,
                e_tok_block, e_tok_wise);

    // 2. Multi-round RNG independence regression (bug-sweep P0-1):
    //    Simulate multi-round joint block verification with Philox-style keyed RNG where the draft key mixes
    //    the round's base counter into the seed (draft_round_seed) instead of reusing absolute positions.
    //    Verifies unbiased target joint distribution across consecutive rounds on:
    //    (a) a 3-token, 4-draft chain (5 emitted positions, P(token 0) == 0.500 throughout)
    //    (b) a 2-draft chain where reusing discarded suffix draws previously caused 0% probability on valid pairs.
    auto splitmix = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    // Exact host mirror of sampler.cu's Philox 4x32-10 uniform generator.
    auto keyed_u = [](uint64_t seed, uint64_t counter) -> float {
        uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
        uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
        for (int i = 0; i < 10; ++i) {
            const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0;
            const uint64_t p1 = (uint64_t) 0xBB67AE85u * c2;
            const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ (uint32_t) i;
            const uint32_t n1 = (uint32_t) p1;
            const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3;
            const uint32_t n3 = (uint32_t) p0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        return (float) (c0 >> 8) * (1.0f / 16777216.0f);
    };
    constexpr uint64_t kDraftKey = 0x64726166745f7131ull;
    constexpr uint64_t kAcceptKey = 0x517cc1b727220a95ull;
    constexpr uint64_t kResidKey = 0x94d049bb133111ebull;
    constexpr uint64_t kPlainKey = 0ull;

    auto run_block_round = [&](const std::vector<Kept>& tgt_rows, const std::vector<Kept>& drf_rows, int n_drafts,
                               uint64_t seed, uint64_t base_ctr, int prev_tok, std::vector<int>& emitted) {
        const uint64_t dseed = seed ^ splitmix(base_ctr);
        std::vector<int> ds((size_t) n_drafts);
        std::vector<Kept> qs((size_t) n_drafts);
        std::vector<Kept> ps((size_t) n_drafts + 1);
        int cur = prev_tok;
        for (int i = 0; i < n_drafts; ++i) {
            qs[(size_t) i] = drf_rows[(size_t) cur];
            ds[(size_t) i] = draw(qs[(size_t) i], keyed_u(dseed ^ kDraftKey, (uint64_t) i));
            ps[(size_t) i] = tgt_rows[(size_t) cur];
            cur = ds[(size_t) i];
        }
        ps[(size_t) n_drafts] = tgt_rows[(size_t) cur];

        std::vector<double> r((size_t) n_drafts + 1, 1.0);
        for (int i = 0; i < n_drafts; ++i) {
            const double qd = prob_of(qs[(size_t) i], ds[(size_t) i]);
            const double pd = prob_of(ps[(size_t) i], ds[(size_t) i]);
            r[(size_t) i + 1] = qd > 0.0 ? std::min(1.0, r[(size_t) i] * (pd / qd)) : 0.0;
        }
        const uint64_t acc_key = seed ^ kAcceptKey ^ (base_ctr * 0x9e3779b97f4a7c15ull);
        const uint64_t res_key = seed ^ kResidKey ^ (base_ctr * 0xbf58476d1ce4e5b9ull);
        int m = 0;
        for (int i = n_drafts; i >= 1; --i) {
            double hi = 0.0;
            if (i == n_drafts) {
                hi = r[(size_t) n_drafts];
            } else {
                double z = 0.0;
                for (size_t k = 0; k < ps[(size_t) i].ids.size(); ++k)
                    z += std::max(0.0, r[(size_t) i] * ps[(size_t) i].p[k] - prob_of(qs[(size_t) i], ps[(size_t) i].ids[k]));
                const double denom = z + (1.0 - r[(size_t) i]);
                hi = (denom > 0.0 && z > 0.0) ? (z / denom) : 0.0;
            }
            const float u = keyed_u(acc_key, (uint64_t) i);
            if ((double) u < hi) {
                m = i;
                break;
            }
        }
        for (int i = 0; i < m; ++i) emitted.push_back(ds[(size_t) i]);
        if (m == n_drafts) {
            emitted.push_back(draw(ps[(size_t) n_drafts], keyed_u(seed ^ kPlainKey, base_ctr + (uint64_t) n_drafts)));
        } else {
            double z = 0.0;
            std::vector<double> res(ps[(size_t) m].ids.size(), 0.0);
            for (size_t k = 0; k < ps[(size_t) m].ids.size(); ++k) {
                const double v = r[(size_t) m] * ps[(size_t) m].p[k] - prob_of(qs[(size_t) m], ps[(size_t) m].ids[k]);
                z += res[k] = v > 0.0 ? v : 0.0;
            }
            const float u = keyed_u(res_key, (uint64_t) m);
            if (!(z > 0.0)) {
                emitted.push_back(draw(ps[(size_t) m], u));
            } else {
                double cum = 0.0;
                int pick = ps[(size_t) m].ids.back();
                for (size_t k = 0; k < ps[(size_t) m].ids.size(); ++k) {
                    if (res[k] <= 0.0) continue;
                    pick = ps[(size_t) m].ids[k];
                    cum += res[k] / z;
                    if ((double) u < cum) break;
                }
                emitted.push_back(pick);
            }
        }
    };

    // (a) 3-token, 4-draft multi-round test (true marginal P(tok 0) == 0.500 at every position 0..4)
    {
        const Kept p_row{{0, 1, 2}, {0.5, 0.3, 0.2}};
        const Kept q_row{{0, 1, 2}, {0.2, 0.5, 0.3}};
        const std::vector<Kept> tgt_rows(3, p_row), drf_rows(3, q_row);
        const long trials = 250000 * test_scale();
        long c0[5] = {};
        double tot_rounds = 0.0, tot_toks = 0.0;
        for (long tr = 0; tr < trials; ++tr) {
            const uint64_t seed = 0x100000000ull + (uint64_t) tr;
            std::vector<int> out;
            out.reserve(8);
            uint64_t ctr = 0;
            int prev = 0;
            while (out.size() < 5) {
                const size_t before = out.size();
                run_block_round(tgt_rows, drf_rows, 4, seed, ctr, prev, out);
                ctr += (uint64_t) (out.size() - before);
                prev = out.back();
                tot_rounds += 1.0;
                tot_toks += (double) (out.size() - before);
            }
            for (int pos = 0; pos < 5; ++pos)
                if (out[(size_t) pos] == 0) ++c0[pos];
        }
        double worst_z = 0.0;
        for (int pos = 0; pos < 5; ++pos) {
            const double f = (double) c0[pos] / (double) trials;
            const double se = std::sqrt(0.25 / (double) trials);
            const double z = std::fabs(f - 0.5) / se;
            worst_z = std::max(worst_z, z);
            CHECK(z < 5.0, "multi-round block verify pos %d: P(0)=%.5f vs 0.50000 (z=%.2f)", pos, f, z);
        }
        std::printf("  %-52s ok (worst z=%.2f, %.2f tok/round)\n", "joint block verify (multi-round RNG independence)",
                    worst_z, tot_toks / tot_rounds);
    }
    // (b) 2-draft state-dependent chain (pair (1, 0) has exact prob 0.25; reused-RNG bug drove it to 0)
    {
        const Kept p_a{{0, 1}, {0.5, 0.5}};
        const Kept q_a{{0, 1}, {0.8, 0.2}};
        const Kept p_b{{0, 1}, {0.5, 0.5}};
        const Kept q_b{{0, 1}, {0.2, 0.8}};
        const std::vector<Kept> tgt_rows = {p_a, p_b}, drf_rows = {q_a, q_b};
        const long trials = 200000 * test_scale();
        long pairs[4] = {};
        for (long tr = 0; tr < trials; ++tr) {
            const uint64_t seed = 0x200000000ull + (uint64_t) tr;
            std::vector<int> out;
            out.reserve(6);
            uint64_t ctr = 0;
            int prev = 0;
            while (out.size() < 2) {
                const size_t before = out.size();
                run_block_round(tgt_rows, drf_rows, 2, seed, ctr, prev, out);
                ctr += (uint64_t) (out.size() - before);
                prev = out.back();
            }
            ++pairs[out[0] * 2 + out[1]];
        }
        double worst_z = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double f = (double) pairs[k] / (double) trials;
            const double se = std::sqrt(0.25 * 0.75 / (double) trials);
            const double z = std::fabs(f - 0.25) / se;
            worst_z = std::max(worst_z, z);
            CHECK(z < 5.0, "multi-round 2-draft pair %d: %.5f vs 0.25000 (z=%.2f)", k, f, z);
        }
        std::printf("  %-52s ok (worst z=%.2f across all 4 pairs)\n", "joint block verify (multi-round 2-draft chain)",
                    worst_z);
    }
}

}  // namespace

int main() {
    Rng rng(0x9e3779b97f4a7c15ull);
    std::printf("one row: the output is distributed as p\n");
    const int V = 12;
    const std::vector<float> lg = rand_logits(V, 3.0f, rng), lg2 = rand_logits(V, 3.0f, rng);
    const long N = 120000;
    check_row("q = the request's chain (T 1, top_p 1)", kept_list(lg, 1.0f, 0, 1.0f, 0.0f), kept_list(lg2, 1.0f, 0, 1.0f, 0.0f), V, -1, N, rng);
    check_row("q at 0.7x the temperature (DS4_DSPARK_QTEMP)", kept_list(lg, 1.0f, 0, 1.0f, 0.0f), kept_list(lg2, 0.7f, 0, 1.0f, 0.0f), V, -1, N, rng);
    check_row("q at 1.3x the temperature", kept_list(lg, 1.0f, 0, 1.0f, 0.0f), kept_list(lg2, 1.3f, 0, 1.0f, 0.0f), V, -1, N, rng);
    check_row("temperature 0.6, top_p 0.9", kept_list(lg, 0.6f, 0, 0.9f, 0.0f), kept_list(lg2, 0.6f, 0, 0.9f, 0.0f), V, -1, N, rng);
    check_row("p cut by top_p 0.5, q whole", kept_list(lg, 1.0f, 0, 0.5f, 0.0f), kept_list(lg2, 1.0f, 0, 1.0f, 0.0f), V, -1, N, rng);
    check_row("p whole, q cut by top_p 0.5", kept_list(lg, 1.0f, 0, 1.0f, 0.0f), kept_list(lg2, 1.0f, 0, 0.5f, 0.0f), V, -1, N, rng);
    check_row("top_k 4 and min_p 0.1", kept_list(lg, 1.0f, 4, 1.0f, 0.1f), kept_list(lg2, 1.0f, 4, 1.0f, 0.1f), V, -1, N, rng);
    check_row("p == q (acceptance 1)", kept_list(lg, 1.0f, 0, 1.0f, 0.0f), kept_list(lg, 1.0f, 0, 1.0f, 0.0f), V, -1, N, rng);
    check_row("disjoint lists (top_k 3 of two peaks)", kept_list({9, 8, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1.0f, 3, 1.0f, 0.0f),
              kept_list({0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 8, 7}, 1.0f, 3, 1.0f, 0.0f), V, -1, N, rng);
    check_row("one token lists", kept_list(lg, 1.0f, 1, 1.0f, 0.0f), kept_list(lg2, 1.0f, 1, 1.0f, 0.0f), V, -1, N, rng);
    {
        const Kept pt = kept_list(lg, 1.0f, 0, 1.0f, 0.0f);
        Kept pt_q;   // the drafter's argmax: a point at the draft
        pt_q.ids = {kept_list(lg2, 1.0f, 0, 1.0f, 0.0f).ids[0]};
        pt_q.p = {1.0};
        check_row("q a point at the draft (the argmax draft)", pt, pt_q, V, -1, N, rng);
        // a draft from any other source (a lookup's, one p's cut leaves out) is judged as a point: exact for every token
        for (const float tp : {1.0f, 0.3f}) {
            const Kept pc = kept_list(lg, 1.0f, 0, tp, 0.0f);
            for (int d = 0; d < V; ++d) {
                Kept pq;
                pq.ids = {d};
                pq.p = {1.0};
                char name[96];
                std::snprintf(name, sizeof name, "a draft taken as a point: token %d, p cut at top_p %.1f", d, tp);
                check_row(name, pc, pq, V, d, 30000, rng, true);
            }
            std::printf("  %-52s ok (%d tokens, p cut at top_p %.1f)\n", "every draft taken as a point", V, tp);
        }
        // a draft q does not hold: the plain draw, exact whatever the draft
        const Kept q3 = kept_list(lg2, 1.0f, 3, 1.0f, 0.0f);
        int absent = 0;
        while (prob_of(q3, absent) > 0.0) ++absent;
        check_row("a draft q does not hold (the plain draw)", pt, q3, V, absent, N, rng);
    }
    {   // a 64-token list, the sampler's widest
        const int W = 200;
        check_row("64-token lists", kept_list(rand_logits(W, 2.0f, rng), 1.0f, 0, 1.0f, 0.0f), kept_list(rand_logits(W, 2.0f, rng), 1.0f, 0, 1.0f, 0.0f), W, -1, 100000, rng);
    }
    std::printf("a round of %d drafts and the token after them: the first 3 tokens written\n", kN);
    check_round("T 1, top_p 1, q at T 1", 1.0f, 1.0f, 1.0f, false, 80000, rng);
    check_round("T 1, top_p 0.8, q at T 1", 1.0f, 0.8f, 1.0f, false, 80000, rng);
    check_round("T 0.8, top_p 1, q at 0.7x", 0.8f, 1.0f, 0.56f, false, 80000, rng);
    check_round("the drafter's argmax as q (points)", 1.0f, 1.0f, 1.0f, true, 80000, rng);
    std::printf("the record\n");
    check_record();
    std::printf("joint block verification (Sun et al., ICLR 2025)\n");
    check_block_verify(rng);
    if (g_fail != 0) {
        std::printf("ds4_dspark_sample_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ds4_dspark_sample_test: ok\n");
    return 0;
}
