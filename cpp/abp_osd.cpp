// Bit-packed OpenMP C++ engine for Row-Only MRB F2 Gaussian Elimination,
// Classical Jiang-Narayanan Adaptive Belief Propagation (exact log-domain SPA),
// Ordered Statistics Decoding (OSD-0/1/2/3/4 with Taipale-Pursley & MRB ML pruning),
// and Kaneko / Taipale-Pursley ML certification.
//
// Compile:
//   g++ -O3 -march=native -fopenmp -shared -fPIC cpp/abp_osd.cpp -o cpp/libabp_osd.so

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int MAX_W = 8; // Supports up to N = 512 bits

struct BitVec {
    uint64_t w[MAX_W];

    inline void zero(int W) {
        for (int i = 0; i < W; ++i) w[i] = 0ULL;
    }
    inline bool get(int bit) const {
        return (w[bit >> 6] >> (bit & 63)) & 1ULL;
    }
    inline void set(int bit) {
        w[bit >> 6] |= (1ULL << (bit & 63));
    }
    inline void flip(int bit) {
        w[bit >> 6] ^= (1ULL << (bit & 63));
    }
    inline void xor_with(const BitVec& o, int W) {
        for (int i = 0; i < W; ++i) w[i] ^= o.w[i];
    }
    inline int popcount_and(const BitVec& o, int W) const {
        int c = 0;
        for (int i = 0; i < W; ++i) c += __builtin_popcountll(w[i] & o.w[i]);
        return c;
    }
};

// Compute channel discrepancy sum_{i: cw[i] != hard_y[i]} abs_y[i]
static inline double bitvec_discrepancy(
    const BitVec& cw,
    const BitVec& hard_y,
    const double* abs_y,
    int W
) {
    double disc = 0.0;
    for (int wi = 0; wi < W; ++wi) {
        uint64_t diff = cw.w[wi] ^ hard_y.w[wi];
        int base = wi << 6;
        while (diff) {
            int b = __builtin_ctzll(diff);
            disc += abs_y[base + b];
            diff &= (diff - 1ULL);
        }
    }
    return disc;
}

// Compute Hamming distance between cw and hard_y
static inline int bitvec_hamming(const BitVec& cw, const BitVec& hard_y, int W) {
    int h = 0;
    for (int wi = 0; wi < W; ++wi) {
        h += __builtin_popcountll(cw.w[wi] ^ hard_y.w[wi]);
    }
    return h;
}

// Check exact Taipale-Pursley / Kaneko ML optimality condition:
// Candidate cw is PROVABLY ML optimal if:
//   |E(cw)| < d_min  AND  D(cw) < sum of smallest (d_min - |E(cw)|) values of |y_i| for i not in E(cw).
// Expects channel indices sorted ascending in abs_y in `asc_y_order[0..N-1]`.
static inline bool is_kaneko_ml_optimal(
    const BitVec& cw,
    const BitVec& hard_y,
    const double* abs_y,
    const int* asc_y_order,
    int N,
    int W,
    int d_min,
    double disc_cw
) {
    int e_cnt = bitvec_hamming(cw, hard_y, W);
    if (e_cnt >= d_min) return false;
    int need = d_min - e_cnt;
    double rhs = 0.0;
    int taken = 0;
    for (int idx = 0; idx < N && taken < need; ++idx) {
        int col = asc_y_order[idx];
        if (cw.get(col) == hard_y.get(col)) {
            rhs += abs_y[col];
            ++taken;
        }
    }
    if (taken < need) return false;
    return disc_cw < rhs - 1e-12;
}

// Perform row-only full F2 MRB Gaussian elimination on H_orig (M x N):
// Orders columns ascending by `abs_rel[col]` (least reliable first), tie-breaking by col index.
// Outputs:
//   H_mrb[0..M-1]: row-reduced parity-check matrix in ORIGINAL column coordinates
//   lrb_cols[0..M-1]: the M independent LRB pivot columns (row r has 1 at lrb_cols[r] and 0 at all other lrb_cols)
//   mrb_cols[0..K-1]: the K = N - M MRB columns, sorted ASCENDING by abs_rel[col] (least reliable MRB first)
static void row_only_mrb_ge(
    const BitVec* H_orig,
    const double* abs_rel,
    int M,
    int N,
    int W,
    BitVec* H_mrb,
    int* lrb_cols,
    int* mrb_cols
) {
    for (int r = 0; r < M; ++r) H_mrb[r] = H_orig[r];

    int order[512];
    for (int j = 0; j < N; ++j) order[j] = j;
    std::sort(order, order + N, [&](int a, int b) {
        if (abs_rel[a] != abs_rel[b]) return abs_rel[a] < abs_rel[b];
        return a < b;
    });

    uint8_t is_lrb[512];
    std::memset(is_lrb, 0, N);

    int piv_row = 0;
    for (int idx = 0; idx < N && piv_row < M; ++idx) {
        int col = order[idx];
        int found = -1;
        for (int r = piv_row; r < M; ++r) {
            if (H_mrb[r].get(col)) {
                found = r;
                break;
            }
        }
        if (found < 0) continue;
        if (found != piv_row) {
            std::swap(H_mrb[piv_row], H_mrb[found]);
        }
        const BitVec piv_vec = H_mrb[piv_row];
        for (int r = 0; r < M; ++r) {
            if (r != piv_row && H_mrb[r].get(col)) {
                H_mrb[r].xor_with(piv_vec, W);
            }
        }
        lrb_cols[piv_row] = col;
        is_lrb[col] = 1;
        ++piv_row;
    }

    int k_idx = 0;
    for (int idx = 0; idx < N; ++idx) {
        int col = order[idx];
        if (!is_lrb[col]) {
            mrb_cols[k_idx++] = col;
        }
    }
}

// Re-encode MRB hard decisions `hard_dec` using H_mrb (lrb_cols, mrb_cols) to produce OSD-0 codeword c0,
// and build `col_flips[0..K-1]` where col_flips[j] flips MRB bit mrb_cols[j] and all dependent LRB bits.
static void build_osd_basis(
    const BitVec* H_mrb,
    const int* lrb_cols,
    const int* mrb_cols,
    const BitVec& hard_dec,
    int M,
    int K,
    int W,
    BitVec& c0,
    BitVec* col_flips
) {
    BitVec mrb_mask;
    mrb_mask.zero(W);
    for (int j = 0; j < K; ++j) {
        if (hard_dec.get(mrb_cols[j])) mrb_mask.set(mrb_cols[j]);
    }
    c0 = mrb_mask;
    for (int r = 0; r < M; ++r) {
        int parity = H_mrb[r].popcount_and(mrb_mask, W) & 1;
        if (parity) c0.set(lrb_cols[r]);
    }
    for (int j = 0; j < K; ++j) {
        int mc = mrb_cols[j];
        col_flips[j].zero(W);
        col_flips[j].set(mc);
        for (int r = 0; r < M; ++r) {
            if (H_mrb[r].get(mc)) {
                col_flips[j].set(lrb_cols[r]);
            }
        }
    }
}

// Evaluate OSD up to `order` (0, 1, 2, 3, or 4) on a single already-reduced H_mrb basis,
// updating `best_cw` and `best_disc` (always scored against true channel hard_y & abs_y).
// Note: MRB lower-bound pruning is mathematically valid ONLY when `same_as_channel_order == true`
// (i.e., when MRB was ordered by channel |y| and hard_dec == hard_y).
// Taipale-Pursley pruning (`d_min > 0`) is ALWAYS mathematically valid for ANY basis!
static bool run_osd_on_basis(
    const BitVec* H_mrb,
    const int* lrb_cols,
    const int* mrb_cols,
    const BitVec& hard_dec,
    const BitVec& hard_y,
    const double* abs_y,
    const int* asc_y_order,
    int M,
    int N,
    int K,
    int W,
    int order,
    int d_min,
    bool same_as_channel_order,
    BitVec& best_cw,
    double& best_disc
) {
    BitVec c0;
    BitVec col_flips[512];
    build_osd_basis(H_mrb, lrb_cols, mrb_cols, hard_dec, M, K, W, c0, col_flips);

    // Precompute MRB channel magnitudes for exact lower bound when same_as_channel_order
    double mrb_abs_y[512];
    for (int j = 0; j < K; ++j) mrb_abs_y[j] = abs_y[mrb_cols[j]];

    // Order 0
    {
        double d0 = bitvec_discrepancy(c0, hard_y, abs_y, W);
        if (d0 < best_disc) {
            best_disc = d0;
            best_cw = c0;
            if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                return true;
            }
        }
    }
    if (order <= 0) return false;
    if (same_as_channel_order && best_disc <= mrb_abs_y[0] + 1e-12) return true;

    // Order 1
    for (int i = 0; i < K; ++i) {
        if (same_as_channel_order && mrb_abs_y[i] >= best_disc) break;
        BitVec c1 = c0;
        c1.xor_with(col_flips[i], W);
        double d1 = bitvec_discrepancy(c1, hard_y, abs_y, W);
        if (d1 < best_disc) {
            best_disc = d1;
            best_cw = c1;
            if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                return true;
            }
        }
    }
    if (order <= 1) return false;
    if (same_as_channel_order && K >= 2 && best_disc <= mrb_abs_y[0] + mrb_abs_y[1] + 1e-12) return true;

    // Order 2
    for (int i = 0; i < K; ++i) {
        if (same_as_channel_order && i + 1 < K && mrb_abs_y[i] + mrb_abs_y[i + 1] >= best_disc) break;
        BitVec ci = c0;
        ci.xor_with(col_flips[i], W);
        for (int j = i + 1; j < K; ++j) {
            if (same_as_channel_order && mrb_abs_y[i] + mrb_abs_y[j] >= best_disc) break;
            BitVec c2 = ci;
            c2.xor_with(col_flips[j], W);
            double d2 = bitvec_discrepancy(c2, hard_y, abs_y, W);
            if (d2 < best_disc) {
                best_disc = d2;
                best_cw = c2;
                if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                    return true;
                }
            }
        }
    }
    if (order <= 2) return false;
    if (same_as_channel_order && K >= 3 && best_disc <= mrb_abs_y[0] + mrb_abs_y[1] + mrb_abs_y[2] + 1e-12) return true;

    // Order 3
    for (int i = 0; i < K; ++i) {
        if (same_as_channel_order && i + 2 < K &&
            mrb_abs_y[i] + mrb_abs_y[i + 1] + mrb_abs_y[i + 2] >= best_disc) break;
        BitVec ci = c0;
        ci.xor_with(col_flips[i], W);
        for (int j = i + 1; j < K; ++j) {
            if (same_as_channel_order && j + 1 < K &&
                mrb_abs_y[i] + mrb_abs_y[j] + mrb_abs_y[j + 1] >= best_disc) break;
            BitVec cij = ci;
            cij.xor_with(col_flips[j], W);
            for (int l = j + 1; l < K; ++l) {
                if (same_as_channel_order &&
                    mrb_abs_y[i] + mrb_abs_y[j] + mrb_abs_y[l] >= best_disc) break;
                BitVec c3 = cij;
                c3.xor_with(col_flips[l], W);
                double d3 = bitvec_discrepancy(c3, hard_y, abs_y, W);
                if (d3 < best_disc) {
                    best_disc = d3;
                    best_cw = c3;
                    if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                        return true;
                    }
                }
            }
        }
    }
    if (order <= 3) return false;
    if (same_as_channel_order && K >= 4 &&
        best_disc <= mrb_abs_y[0] + mrb_abs_y[1] + mrb_abs_y[2] + mrb_abs_y[3] + 1e-12) return true;

    // Order 4
    for (int i = 0; i < K; ++i) {
        if (same_as_channel_order && i + 3 < K &&
            mrb_abs_y[i] + mrb_abs_y[i + 1] + mrb_abs_y[i + 2] + mrb_abs_y[i + 3] >= best_disc) break;
        BitVec ci = c0;
        ci.xor_with(col_flips[i], W);
        for (int j = i + 1; j < K; ++j) {
            if (same_as_channel_order && j + 2 < K &&
                mrb_abs_y[i] + mrb_abs_y[j] + mrb_abs_y[j + 1] + mrb_abs_y[j + 2] >= best_disc) break;
            BitVec cij = ci;
            cij.xor_with(col_flips[j], W);
            for (int l = j + 1; l < K; ++l) {
                if (same_as_channel_order && l + 1 < K &&
                    mrb_abs_y[i] + mrb_abs_y[j] + mrb_abs_y[l] + mrb_abs_y[l + 1] >= best_disc) break;
                BitVec cijl = cij;
                cijl.xor_with(col_flips[l], W);
                for (int q = l + 1; q < K; ++q) {
                    if (same_as_channel_order &&
                        mrb_abs_y[i] + mrb_abs_y[j] + mrb_abs_y[l] + mrb_abs_y[q] >= best_disc) break;
                    BitVec c4 = cijl;
                    c4.xor_with(col_flips[q], W);
                    double d4 = bitvec_discrepancy(c4, hard_y, abs_y, W);
                    if (d4 < best_disc) {
                        best_disc = d4;
                        best_cw = c4;
                        if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

static bool syndrome_is_zero(const BitVec* H, const BitVec& cw, int M, int W) {
    for (int r = 0; r < M; ++r) {
        if (H[r].popcount_and(cw, W) & 1) return false;
    }
    return true;
}

// One exact double log-domain Sum-Product (tanh-rule) check-to-variable update on H_mrb
static void spa_extrinsic_step(
    const BitVec* H_mrb,
    const double* L,
    int M,
    int N,
    int W,
    double* L_ext
) {
    std::memset(L_ext, 0, sizeof(double) * N);
    int nbrs[512];
    double log_tanh_vals[512];
    int signs[512];

    for (int r = 0; r < M; ++r) {
        int deg = 0;
        int total_sign = 1;
        int zero_cnt = 0;
        int zero_idx = -1;
        double sum_lt = 0.0;

        for (int wi = 0; wi < W; ++wi) {
            uint64_t word = H_mrb[r].w[wi];
            int base = wi << 6;
            while (word) {
                int b = __builtin_ctzll(word);
                int col = base + b;
                double lv = L[col];
                int s = (lv < 0.0) ? -1 : 1;
                double a = std::fabs(lv);
                nbrs[deg] = col;
                signs[deg] = s;
                if (a < 1e-12) {
                    ++zero_cnt;
                    zero_idx = deg;
                    log_tanh_vals[deg] = 0.0;
                } else {
                    total_sign *= s;
                    // Exact log(tanh(a/2)) = log(1 - 2/(exp(a) + 1))
                    double lt;
                    if (a > 36.0) {
                        lt = -2.0 * std::exp(-a);
                    } else if (a < 1e-4) {
                        lt = std::log(0.5 * a);
                    } else {
                        lt = std::log1p(-2.0 / (std::exp(a) + 1.0));
                    }
                    log_tanh_vals[deg] = lt;
                    sum_lt += lt;
                }
                ++deg;
                word &= (word - 1ULL);
            }
        }

        if (zero_cnt >= 2) {
            // Every extrinsic message has at least one zero factor -> 0
            continue;
        }
        if (zero_cnt == 1) {
            // Only the unique zero variable gets a nonzero message
            int col = nbrs[zero_idx];
            double u = std::exp(sum_lt); // product of tanh(|L_k|/2) over k != zero_idx
            double mag;
            if (u >= 1.0 - 1e-15) {
                mag = 36.0;
            } else if (u < 1e-15) {
                mag = 2.0 * u;
            } else {
                mag = std::log((1.0 + u) / (1.0 - u));
            }
            L_ext[col] += static_cast<double>(total_sign) * mag;
            continue;
        }

        for (int k = 0; k < deg; ++k) {
            int col = nbrs[k];
            double excl_lt = sum_lt - log_tanh_vals[k];
            int msg_sign = total_sign * signs[k];
            double u = std::exp(excl_lt);
            double mag;
            if (u >= 1.0 - 1e-15) {
                mag = 36.0;
            } else if (u < 1e-15) {
                mag = 2.0 * u;
            } else {
                mag = std::log((1.0 + u) / (1.0 - u));
            }
            L_ext[col] += static_cast<double>(msg_sign) * mag;
        }
    }
}

extern "C" {

// Batch Row-Only MRB GE:
// Inputs:
//   H_u8: (M, N) uint8 static parity-check matrix
//   abs_rel: (B, N) float32 reliability magnitudes |L|
//   hard_b: (B, N) uint8 hard decisions (0 or 1, with zero tie-break already resolved)
// Outputs:
//   H_mrb_out: (B, M, N) uint8 adapted parity-check matrices (original column coordinates!)
//   syn_out: (B, M) uint8 adapted binary syndromes H_mrb @ hard_b mod 2
//   lrb_out: (B, M) int32 LRB pivot column indices
//   mrb_out: (B, K) int32 MRB column indices (sorted ascending by abs_rel)
// Returns elapsed wall-clock time in microseconds.
double mrb_ge_batch(
    const uint8_t* H_u8,
    const float* abs_rel,
    const uint8_t* hard_b,
    int B,
    int M,
    int N,
    int num_threads,
    uint8_t* H_mrb_out,
    uint8_t* syn_out,
    int32_t* lrb_out,
    int32_t* mrb_out
) {
    const int W = (N + 63) / 64;
    const int K = N - M;
    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(static) if(B >= 8)
#endif
    for (int b = 0; b < B; ++b) {
        double rel_d[512];
        BitVec hb;
        hb.zero(W);
        const float* rb = abs_rel + (size_t)b * N;
        const uint8_t* hbb = hard_b + (size_t)b * N;
        for (int j = 0; j < N; ++j) {
            rel_d[j] = static_cast<double>(rb[j]);
            if (hbb[j]) hb.set(j);
        }

        BitVec H_mrb[512];
        int lrb_cols[512];
        int mrb_cols[512];
        row_only_mrb_ge(H_orig, rel_d, M, N, W, H_mrb, lrb_cols, mrb_cols);

        uint8_t* H_dst = H_mrb_out + (size_t)b * M * N;
        uint8_t* s_dst = syn_out + (size_t)b * M;
        int32_t* l_dst = lrb_out + (size_t)b * M;
        int32_t* m_dst = mrb_out + (size_t)b * K;

        for (int r = 0; r < M; ++r) {
            l_dst[r] = lrb_cols[r];
            s_dst[r] = static_cast<uint8_t>(H_mrb[r].popcount_and(hb, W) & 1);
            uint8_t* row_ptr = H_dst + (size_t)r * N;
            for (int c = 0; c < N; ++c) {
                row_ptr[c] = H_mrb[r].get(c) ? 1 : 0;
            }
        }
        for (int j = 0; j < K; ++j) m_dst[j] = mrb_cols[j];
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Batch OSD-p (order in 0..4):
// Supports either channel-only OSD (when L_dec == nullptr, MRB ordered by |y|)
// or decoder-guided OSD (when L_dec != nullptr, MRB ordered by |L_dec| and hard decisions from L_dec,
// while EVERY candidate codeword is scored by true channel ML discrepancy against y!).
// Also accepts optional initial candidate `init_cw` (if non-null and valid codeword, seeds best_cw).
// Returns elapsed wall-clock time in microseconds.
double osd_batch(
    const uint8_t* H_u8,
    const float* y_ch,
    const float* L_dec,
    int B,
    int M,
    int N,
    int order,
    int d_min,
    int num_threads,
    uint8_t* out_cw,
    uint8_t* out_ml_cert
) {
    const int W = (N + 63) / 64;
    const int K = N - M;
    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 4) if(B >= 4)
#endif
    for (int b = 0; b < B; ++b) {
        const float* yb = y_ch + (size_t)b * N;
        double abs_y[512];
        BitVec hard_y;
        hard_y.zero(W);
        int asc_y_order[512];
        for (int j = 0; j < N; ++j) {
            double yv = static_cast<double>(yb[j]);
            abs_y[j] = std::fabs(yv);
            if (yv < 0.0) hard_y.set(j);
            asc_y_order[j] = j;
        }
        std::sort(asc_y_order, asc_y_order + N, [&](int a, int b) {
            if (abs_y[a] != abs_y[b]) return abs_y[a] < abs_y[b];
            return a < b;
        });

        double abs_rel[512];
        BitVec hard_dec;
        hard_dec.zero(W);
        bool same_order = (L_dec == nullptr);
        if (same_order) {
            for (int j = 0; j < N; ++j) abs_rel[j] = abs_y[j];
            hard_dec = hard_y;
        } else {
            const float* lb = L_dec + (size_t)b * N;
            for (int j = 0; j < N; ++j) {
                double lv = static_cast<double>(lb[j]);
                abs_rel[j] = std::fabs(lv);
                bool bit = (lv < 0.0) || (lv == 0.0 && yb[j] < 0.0f);
                if (bit) hard_dec.set(j);
            }
        }

        BitVec best_cw;
        best_cw.zero(W);
        double best_disc = std::numeric_limits<double>::infinity();
        bool ml_opt = false;

        // Check if hard_y is already a valid codeword
        if (syndrome_is_zero(H_orig, hard_y, M, W)) {
            best_cw = hard_y;
            best_disc = 0.0;
            ml_opt = true;
        } else {
            // Also check if hard_dec is already a valid codeword
            if (!same_order && syndrome_is_zero(H_orig, hard_dec, M, W)) {
                best_cw = hard_dec;
                best_disc = bitvec_discrepancy(hard_dec, hard_y, abs_y, W);
                if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                    ml_opt = true;
                }
            }
            if (!ml_opt) {
                BitVec H_mrb[512];
                int lrb_cols[512];
                int mrb_cols[512];
                row_only_mrb_ge(H_orig, abs_rel, M, N, W, H_mrb, lrb_cols, mrb_cols);
                ml_opt = run_osd_on_basis(
                    H_mrb, lrb_cols, mrb_cols, hard_dec, hard_y, abs_y, asc_y_order,
                    M, N, K, W, order, d_min, same_order, best_cw, best_disc
                );
            }
        }

        uint8_t* dst = out_cw + (size_t)b * N;
        for (int j = 0; j < N; ++j) dst[j] = best_cw.get(j) ? 1 : 0;
        if (out_ml_cert) out_ml_cert[b] = ml_opt ? 1 : 0;
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Batch OSD-1 across T already-computed H_mrb bases (or from a trajectory of L_hist[B, T, N]):
// Zero extra GE if H_mrb is reused; here computes exact multi-basis OSD-order scoring by channel y.
double multi_basis_osd_batch(
    const uint8_t* H_u8,
    const float* y_ch,
    const float* L_traj, // shape (B, T, N)
    const uint8_t* H_mrb_traj, // shape (B, T, M, N) optional; if nullptr, computes GE from L_traj
    const int32_t* lrb_traj,   // shape (B, T, M) optional
    const int32_t* mrb_traj,   // shape (B, T, K) optional
    int B,
    int T,
    int M,
    int N,
    int order,
    int d_min,
    int num_threads,
    uint8_t* out_cw,
    uint8_t* out_ml_cert
) {
    const int W = (N + 63) / 64;
    const int K = N - M;
    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 4) if(B >= 4)
#endif
    for (int b = 0; b < B; ++b) {
        const float* yb = y_ch + (size_t)b * N;
        double abs_y[512];
        BitVec hard_y;
        hard_y.zero(W);
        int asc_y_order[512];
        for (int j = 0; j < N; ++j) {
            double yv = static_cast<double>(yb[j]);
            abs_y[j] = std::fabs(yv);
            if (yv < 0.0) hard_y.set(j);
            asc_y_order[j] = j;
        }
        std::sort(asc_y_order, asc_y_order + N, [&](int a, int b) {
            if (abs_y[a] != abs_y[b]) return abs_y[a] < abs_y[b];
            return a < b;
        });

        BitVec best_cw;
        best_cw.zero(W);
        double best_disc = std::numeric_limits<double>::infinity();
        bool ml_opt = false;

        if (syndrome_is_zero(H_orig, hard_y, M, W)) {
            best_cw = hard_y;
            best_disc = 0.0;
            ml_opt = true;
        }

        for (int t = 0; t < T && !ml_opt; ++t) {
            const float* lt = L_traj + ((size_t)b * T + t) * N;
            double abs_rel[512];
            BitVec hard_dec;
            hard_dec.zero(W);
            for (int j = 0; j < N; ++j) {
                double lv = static_cast<double>(lt[j]);
                abs_rel[j] = std::fabs(lv);
                bool bit = (lv < 0.0) || (lv == 0.0 && yb[j] < 0.0f);
                if (bit) hard_dec.set(j);
            }
            if (syndrome_is_zero(H_orig, hard_dec, M, W)) {
                double d = bitvec_discrepancy(hard_dec, hard_y, abs_y, W);
                if (d < best_disc) {
                    best_disc = d;
                    best_cw = hard_dec;
                    if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                        ml_opt = true;
                        break;
                    }
                }
            }

            BitVec H_mrb[512];
            int lrb_cols[512];
            int mrb_cols[512];
            if (H_mrb_traj != nullptr && lrb_traj != nullptr && mrb_traj != nullptr) {
                const uint8_t* hsrc = H_mrb_traj + ((size_t)b * T + t) * M * N;
                const int32_t* lsrc = lrb_traj + ((size_t)b * T + t) * M;
                const int32_t* msrc = mrb_traj + ((size_t)b * T + t) * K;
                for (int r = 0; r < M; ++r) {
                    H_mrb[r].zero(W);
                    for (int c = 0; c < N; ++c) {
                        if (hsrc[(size_t)r * N + c]) H_mrb[r].set(c);
                    }
                    lrb_cols[r] = lsrc[r];
                }
                for (int j = 0; j < K; ++j) mrb_cols[j] = msrc[j];
            } else {
                row_only_mrb_ge(H_orig, abs_rel, M, N, W, H_mrb, lrb_cols, mrb_cols);
            }

            ml_opt = run_osd_on_basis(
                H_mrb, lrb_cols, mrb_cols, hard_dec, hard_y, abs_y, asc_y_order,
                M, N, K, W, order, d_min, false, best_cw, best_disc
            );
        }

        uint8_t* dst = out_cw + (size_t)b * N;
        for (int j = 0; j < N; ++j) dst[j] = best_cw.get(j) ? 1 : 0;
        if (out_ml_cert) out_ml_cert[b] = ml_opt ? 1 : 0;
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Classical Jiang-Narayanan Adaptive Belief Propagation (ABP):
//   L^(0) = 2 * y / sigma^2
//   For t = 1..T:
//     GE on |L^(t-1)| -> H_mrb^(t)
//     If osd_order >= 0: run OSD-osd_order on H_mrb^(t) (updates best_cw by channel discrepancy)
//     SPA extrinsic update on H_mrb^(t) -> L_ext^(t)
//     L^(t) = L^(t-1) + alpha * L_ext^(t)
//     If osd_order < 0 (Pure ABP): check syndrome(hard(L^(t))) == 0 -> early exit
//     If osd_order >= 0: check Kaneko ML certificate on best_cw -> early exit
// Returns elapsed wall-clock time in microseconds.
double classical_abp_batch(
    const uint8_t* H_u8,
    const float* y_ch,
    double sigma,
    int B,
    int M,
    int N,
    int T,
    double alpha,
    int osd_order, // -1 for Pure ABP (no OSD), 0/1/2 for ABP + OSD-order
    int d_min,
    int num_threads,
    uint8_t* out_cw,
    int32_t* out_ge_count,
    float* out_final_L
) {
    const int W = (N + 63) / 64;
    const int K = N - M;
    const double llr_scale = 2.0 / (sigma * sigma);

    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 4) if(B >= 4)
#endif
    for (int b = 0; b < B; ++b) {
        const float* yb = y_ch + (size_t)b * N;
        double abs_y[512];
        double L[512];
        double L_ext[512];
        BitVec hard_y;
        hard_y.zero(W);
        int asc_y_order[512];

        for (int j = 0; j < N; ++j) {
            double yv = static_cast<double>(yb[j]);
            abs_y[j] = std::fabs(yv);
            L[j] = yv * llr_scale;
            if (yv < 0.0) hard_y.set(j);
            asc_y_order[j] = j;
        }
        std::sort(asc_y_order, asc_y_order + N, [&](int a, int b) {
            if (abs_y[a] != abs_y[b]) return abs_y[a] < abs_y[b];
            return a < b;
        });

        int ge_cnt = 0;
        BitVec best_cw = hard_y;
        double best_disc = std::numeric_limits<double>::infinity();
        bool done = false;

        // Zero-iteration syndrome check on channel hard decision
        if (syndrome_is_zero(H_orig, hard_y, M, W)) {
            best_cw = hard_y;
            best_disc = 0.0;
            done = true;
        }

        for (int t = 0; t < T && !done; ++t) {
            double abs_L[512];
            BitVec hard_L;
            hard_L.zero(W);
            for (int j = 0; j < N; ++j) {
                abs_L[j] = std::fabs(L[j]);
                bool bit = (L[j] < 0.0) || (L[j] == 0.0 && yb[j] < 0.0f);
                if (bit) hard_L.set(j);
            }

            BitVec H_mrb[512];
            int lrb_cols[512];
            int mrb_cols[512];
            row_only_mrb_ge(H_orig, abs_L, M, N, W, H_mrb, lrb_cols, mrb_cols);
            ++ge_cnt;

            if (osd_order >= 0) {
                bool ml_opt = run_osd_on_basis(
                    H_mrb, lrb_cols, mrb_cols, hard_L, hard_y, abs_y, asc_y_order,
                    M, N, K, W, osd_order, d_min, (t == 0), best_cw, best_disc
                );
                if (ml_opt) {
                    done = true;
                    break;
                }
            }

            // SPA update on H_mrb
            spa_extrinsic_step(H_mrb, L, M, N, W, L_ext);
            for (int j = 0; j < N; ++j) {
                L[j] += alpha * L_ext[j];
            }

            // Check updated hard decision
            BitVec hard_new;
            hard_new.zero(W);
            for (int j = 0; j < N; ++j) {
                bool bit = (L[j] < 0.0) || (L[j] == 0.0 && yb[j] < 0.0f);
                if (bit) hard_new.set(j);
            }

            if (osd_order < 0) {
                best_cw = hard_new;
                if (syndrome_is_zero(H_orig, hard_new, M, W)) {
                    done = true;
                }
            } else {
                if (syndrome_is_zero(H_orig, hard_new, M, W)) {
                    double d = bitvec_discrepancy(hard_new, hard_y, abs_y, W);
                    if (d < best_disc) {
                        best_disc = d;
                        best_cw = hard_new;
                        if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                            done = true;
                        }
                    }
                }
            }
        }

        // If osd_order >= 0 and we finished T iterations without Kaneko exit, also test OSD on final L^(T)
        if (!done && osd_order >= 0) {
            double abs_L[512];
            BitVec hard_L;
            hard_L.zero(W);
            for (int j = 0; j < N; ++j) {
                abs_L[j] = std::fabs(L[j]);
                bool bit = (L[j] < 0.0) || (L[j] == 0.0 && yb[j] < 0.0f);
                if (bit) hard_L.set(j);
            }
            BitVec H_mrb[512];
            int lrb_cols[512];
            int mrb_cols[512];
            row_only_mrb_ge(H_orig, abs_L, M, N, W, H_mrb, lrb_cols, mrb_cols);
            ++ge_cnt;
            run_osd_on_basis(
                H_mrb, lrb_cols, mrb_cols, hard_L, hard_y, abs_y, asc_y_order,
                M, N, K, W, osd_order, d_min, false, best_cw, best_disc
            );
        }

        uint8_t* dst = out_cw + (size_t)b * N;
        for (int j = 0; j < N; ++j) dst[j] = best_cw.get(j) ? 1 : 0;
        if (out_ge_count) out_ge_count[b] = ge_cnt;
        if (out_final_L) {
            float* ldst = out_final_L + (size_t)b * N;
            for (int j = 0; j < N; ++j) ldst[j] = static_cast<float>(L[j]);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Multi-Round / Perturbed Restarted Jiang-Narayanan ABP (N_out rounds x N_in iterations + OSD):
// Round 0 uses exact channel |L^(0)|; rounds r = 1..N_out-1 reset L to L^(0) and apply a
// deterministic, strictly codeword-invariant reliability perturbation to |L^(0)| before the first GE
// (escaping 2-XOR MRB trapping sets!). Candidate codewords are ALWAYS scored by exact channel y.
double multi_round_abp_batch(
    const uint8_t* H_u8,
    const float* y_ch,
    double sigma,
    int B,
    int M,
    int N,
    int N_out,
    int N_in,
    double alpha,
    double jitter_scale,
    int osd_order,
    int d_min,
    int num_threads,
    uint8_t* out_cw,
    int32_t* out_ge_count
) {
    const int W = (N + 63) / 64;
    const int K = N - M;
    const double llr_scale = 2.0 / (sigma * sigma);

    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 4) if(B >= 4)
#endif
    for (int b = 0; b < B; ++b) {
        const float* yb = y_ch + (size_t)b * N;
        double abs_y[512];
        double L0[512];
        double L[512];
        double L_ext[512];
        BitVec hard_y;
        hard_y.zero(W);
        int asc_y_order[512];
        double sum_abs_L0 = 0.0;

        for (int j = 0; j < N; ++j) {
            double yv = static_cast<double>(yb[j]);
            abs_y[j] = std::fabs(yv);
            L0[j] = yv * llr_scale;
            sum_abs_L0 += std::fabs(L0[j]);
            if (yv < 0.0) hard_y.set(j);
            asc_y_order[j] = j;
        }
        double mean_abs_L0 = sum_abs_L0 / N;
        std::sort(asc_y_order, asc_y_order + N, [&](int a, int b) {
            if (abs_y[a] != abs_y[b]) return abs_y[a] < abs_y[b];
            return a < b;
        });

        int ge_cnt = 0;
        BitVec best_cw = hard_y;
        double best_disc = std::numeric_limits<double>::infinity();
        bool done = false;

        if (syndrome_is_zero(H_orig, hard_y, M, W)) {
            best_cw = hard_y;
            best_disc = 0.0;
            done = true;
        }

        for (int rnd = 0; rnd < N_out && !done; ++rnd) {
            for (int j = 0; j < N; ++j) L[j] = L0[j];

            for (int t = 0; t < N_in && !done; ++t) {
                double abs_L[512];
                BitVec hard_L;
                hard_L.zero(W);
                for (int j = 0; j < N; ++j) {
                    double al = std::fabs(L[j]);
                    if (rnd > 0 && t == 0) {
                        // Deterministic hash-based perturbation on magnitude ONLY (strictly codeword-invariant!)
                        uint64_t h = (uint64_t)(rnd * 1315423911ULL + j * 2654435761ULL + b * 97531ULL);
                        h ^= (h >> 33); h *= 0xff51afd7ed558ccdULL; h ^= (h >> 33);
                        double u = ((double)(h & 0xFFFFFFULL) / (double)0x1000000ULL) * 2.0 - 1.0; // [-1, 1]
                        al = std::max(1e-6, al + jitter_scale * mean_abs_L0 * u);
                    }
                    abs_L[j] = al;
                    bool bit = (L[j] < 0.0) || (L[j] == 0.0 && yb[j] < 0.0f);
                    if (bit) hard_L.set(j);
                }

                BitVec H_mrb[512];
                int lrb_cols[512];
                int mrb_cols[512];
                row_only_mrb_ge(H_orig, abs_L, M, N, W, H_mrb, lrb_cols, mrb_cols);
                ++ge_cnt;

                if (osd_order >= 0) {
                    bool ml_opt = run_osd_on_basis(
                        H_mrb, lrb_cols, mrb_cols, hard_L, hard_y, abs_y, asc_y_order,
                        M, N, K, W, osd_order, d_min, (rnd == 0 && t == 0), best_cw, best_disc
                    );
                    if (ml_opt) {
                        done = true;
                        break;
                    }
                }

                spa_extrinsic_step(H_mrb, L, M, N, W, L_ext);
                for (int j = 0; j < N; ++j) L[j] += alpha * L_ext[j];

                BitVec hard_new;
                hard_new.zero(W);
                for (int j = 0; j < N; ++j) {
                    bool bit = (L[j] < 0.0) || (L[j] == 0.0 && yb[j] < 0.0f);
                    if (bit) hard_new.set(j);
                }
                if (syndrome_is_zero(H_orig, hard_new, M, W)) {
                    double d = bitvec_discrepancy(hard_new, hard_y, abs_y, W);
                    if (d < best_disc) {
                        best_disc = d;
                        best_cw = hard_new;
                        if (d_min > 0 && is_kaneko_ml_optimal(best_cw, hard_y, abs_y, asc_y_order, N, W, d_min, best_disc)) {
                            done = true;
                        }
                    }
                    if (osd_order < 0 && rnd == 0) {
                        // In pure multi-round ABP, keep searching rounds unless Kaneko certified
                    }
                }
            }
        }

        uint8_t* dst = out_cw + (size_t)b * N;
        for (int j = 0; j < N; ++j) dst[j] = best_cw.get(j) ? 1 : 0;
        if (out_ge_count) out_ge_count[b] = ge_cnt;
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Batch Kaneko / Taipale-Pursley ML certification & syndrome-zero check for Stage A
void stage_a_cert_batch(
    const uint8_t* H_u8,
    const float* y_ch,
    const uint8_t* cand_cw,
    int B,
    int M,
    int N,
    int d_min,
    int num_threads,
    uint8_t* out_syn_zero,
    uint8_t* out_kaneko_cert,
    float* out_discrepancy
) {
    const int W = (N + 63) / 64;
    BitVec H_orig[512];
    for (int r = 0; r < M; ++r) {
        H_orig[r].zero(W);
        for (int c = 0; c < N; ++c) {
            if (H_u8[r * N + c]) H_orig[r].set(c);
        }
    }

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(static) if(B >= 16)
#endif
    for (int b = 0; b < B; ++b) {
        const float* yb = y_ch + (size_t)b * N;
        const uint8_t* cb = cand_cw + (size_t)b * N;
        double abs_y[512];
        BitVec hard_y, cw;
        hard_y.zero(W);
        cw.zero(W);
        int asc_y_order[512];
        for (int j = 0; j < N; ++j) {
            double yv = static_cast<double>(yb[j]);
            abs_y[j] = std::fabs(yv);
            if (yv < 0.0) hard_y.set(j);
            if (cb[j]) cw.set(j);
            asc_y_order[j] = j;
        }
        bool sz = syndrome_is_zero(H_orig, cw, M, W);
        out_syn_zero[b] = sz ? 1 : 0;
        double disc = bitvec_discrepancy(cw, hard_y, abs_y, W);
        out_discrepancy[b] = static_cast<float>(disc);
        if (!sz) {
            out_kaneko_cert[b] = 0;
            continue;
        }
        std::sort(asc_y_order, asc_y_order + N, [&](int a, int b) {
            if (abs_y[a] != abs_y[b]) return abs_y[a] < abs_y[b];
            return a < b;
        });
        out_kaneko_cert[b] = is_kaneko_ml_optimal(cw, hard_y, abs_y, asc_y_order, N, W, d_min, disc) ? 1 : 0;
    }
}

} // extern "C"
