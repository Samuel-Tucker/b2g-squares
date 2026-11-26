// Hardened CUDA Polisher for Large B_2[g] Subsets of {1^2..N^2}
// Convention (Bosio, Riblet & Tarr, arXiv:2607.02728, Section 2):
//   Every integer m has at most g unordered representations m = a^2 + b^2 (a <= b, diagonal a = b INCLUDED).
//
// Heuristic: 256 cooperative CUDA blocks running greedy degree-biased fills,
// targeted single-blocker 1-for-2 swaps, and random k-element kicks.
// Note: Atomic candidate-list ordering makes execution non-deterministic across threads;
// the saved witness files are the reproducible artifacts (verified deterministically on CPU).
//
// Audit-hardened (Codex gpt-6.2-sol audit 2026-11-26):
//   - Checks EVERY CUDA API return code (malloc/memcpy/memset/launch/sync) and exits nonzero on error
//   - Strictly validates CLI arguments, domain limits (N <= 65535, 1 <= G <= 254, shared memory vs device limit)
//   - Strictly parses and independently verifies any warm-start seed BEFORE launching CUDA
//   - Validates returned binary mask bytes and block cardinality agreement before host recount
//   - Fails closed if witness file write fails; handles N = 1 cleanly without log(1) division by zero
//
// Compile: nvcc -O3 -arch=sm_86 b2g_squares_v3_polish.cu -o b2g_v3_polish
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _err = (call);                                                           \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct Edge {
    uint16_t y;
    uint32_t sid;
};

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__global__ void b2g_polish_kernel(
    int N, int G, int num_sums,
    const int* __restrict__ d_row_ptr,
    const uint16_t* __restrict__ d_ey,
    const uint32_t* __restrict__ d_esid,
    const uint8_t* __restrict__ d_init_set,
    int has_init,
    uint8_t* __restrict__ d_rep_all,
    int iters, uint32_t base_seed,
    int* d_block_best_sz,
    uint8_t* d_block_best_set
) {
    extern __shared__ uint8_t smem[];
    uint8_t* s_in = smem;
    size_t off = (static_cast<size_t>(N) + 3u) & ~size_t(3);
    uint16_t* s_free = reinterpret_cast<uint16_t*>(smem + off);
    uint16_t* s_inlist = s_free + N;
    uint16_t* s_oneblk = s_inlist + N;

    __shared__ int s_cnt, s_best, s_free_cnt, s_one_cnt, s_pick, s_kcnt, s_improved;
    __shared__ uint16_t s_kpts[32];
    __shared__ uint32_t s_rng;

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    uint8_t* rep = d_rep_all + static_cast<size_t>(bid) * static_cast<size_t>(num_sums);

    for (int i = tid; i < num_sums; i += blockDim.x) rep[i] = 0;
    for (int i = tid; i < N; i += blockDim.x) s_in[i] = 0;
    if (tid == 0) {
        s_cnt = 0;
        s_best = 0;
        s_rng = base_seed ^ (static_cast<uint32_t>(bid) * 2654435761U + 135792468U);
        if (s_rng == 0) s_rng = 0x9E3779B9U;
        xorshift32(s_rng);
    }
    __syncthreads();

    auto do_add = [&](int x) {
        int beg = d_row_ptr[x], end = d_row_ptr[x + 1];
        for (int e = beg + tid; e < end; e += blockDim.x) {
            uint16_t y = d_ey[e];
            if (y == x || s_in[y]) rep[d_esid[e]]++;
        }
        __syncthreads();
        if (tid == 0) {
            s_in[x] = 1;
            s_inlist[s_cnt++] = static_cast<uint16_t>(x);
        }
        __syncthreads();
    };

    auto do_rem = [&](int x) {
        if (tid == 0) {
            s_in[x] = 0;
            for (int i = 0; i < s_cnt; i++) {
                if (s_inlist[i] == x) {
                    s_inlist[i] = s_inlist[--s_cnt];
                    break;
                }
            }
        }
        __syncthreads();
        int beg = d_row_ptr[x], end = d_row_ptr[x + 1];
        for (int e = beg + tid; e < end; e += blockDim.x) {
            uint16_t y = d_ey[e];
            if (y == x || s_in[y]) rep[d_esid[e]]--;
        }
        __syncthreads();
    };

    if (has_init && (bid % 4 != 3)) {
        for (int x = 0; x < N; x++) {
            if (d_init_set[x]) do_add(x);
        }
        if (tid == 0) {
            s_best = s_cnt;
            d_block_best_sz[bid] = s_cnt;
        }
        for (int x = tid; x < N; x += blockDim.x) {
            d_block_best_set[static_cast<size_t>(bid) * N + x] = s_in[x];
        }
        __syncthreads();
    }

    auto greedy_fill = [&]() {
        while (true) {
            if (tid == 0) s_free_cnt = 0;
            __syncthreads();
            for (int x = tid; x < N; x += blockDim.x) {
                if (s_in[x]) continue;
                int beg = d_row_ptr[x], end = d_row_ptr[x + 1];
                bool ok = true;
                for (int e = beg; e < end; e++) {
                    uint16_t y = d_ey[e];
                    if ((y == x || s_in[y]) && rep[d_esid[e]] >= G) {
                        ok = false;
                        break;
                    }
                }
                if (ok) s_free[atomicAdd(&s_free_cnt, 1)] = static_cast<uint16_t>(x);
            }
            __syncthreads();
            if (s_free_cnt == 0) break;
            if (tid == 0) {
                if ((bid & 1) == 0) {
                    s_pick = s_free[xorshift32(s_rng) % s_free_cnt];
                } else {
                    int bx = s_free[xorshift32(s_rng) % s_free_cnt];
                    int bd = d_row_ptr[bx + 1] - d_row_ptr[bx];
                    for (int k = 0; k < 4; k++) {
                        int cx = s_free[xorshift32(s_rng) % s_free_cnt];
                        int cd = d_row_ptr[cx + 1] - d_row_ptr[cx];
                        if (cd < bd) {
                            bd = cd;
                            bx = cx;
                        }
                    }
                    s_pick = bx;
                }
            }
            __syncthreads();
            do_add(s_pick);
        }
    };

    for (int it = 0; it < iters; it++) {
        greedy_fill();
        if (tid == 0) {
            s_improved = (s_cnt > s_best) ? 1 : 0;
            if (s_improved) {
                s_best = s_cnt;
                d_block_best_sz[bid] = s_cnt;
            }
        }
        __syncthreads();
        if (s_improved) {
            uint8_t* out = d_block_best_set + static_cast<size_t>(bid) * N;
            for (int x = tid; x < N; x += blockDim.x) out[x] = s_in[x];
        }
        __syncthreads();

        if ((it & 1) == 0) {
            if (tid == 0) s_one_cnt = 0;
            __syncthreads();
            for (int x = tid; x < N; x += blockDim.x) {
                if (s_in[x]) continue;
                int beg = d_row_ptr[x], end = d_row_ptr[x + 1];
                int nblk = 0;
                for (int e = beg; e < end; e++) {
                    uint16_t y = d_ey[e];
                    if ((y == x || s_in[y]) && rep[d_esid[e]] >= G) {
                        nblk++;
                        if (nblk > 1) break;
                    }
                }
                if (nblk == 1) s_oneblk[atomicAdd(&s_one_cnt, 1)] = static_cast<uint16_t>(x);
            }
            __syncthreads();
            if (s_one_cnt > 0) {
                if (tid == 0) {
                    int u = s_oneblk[xorshift32(s_rng) % s_one_cnt];
                    int beg = d_row_ptr[u], end = d_row_ptr[u + 1];
                    int blk_y = -1;
                    uint32_t blk_sid = 0;
                    for (int e = beg; e < end; e++) {
                        uint16_t y = d_ey[e];
                        if ((y == u || s_in[y]) && rep[d_esid[e]] >= G) {
                            blk_y = y;
                            blk_sid = d_esid[e];
                            break;
                        }
                    }
                    s_pick = u;
                    s_kcnt = 0;
                    if (blk_y >= 0 && blk_y != u && s_in[blk_y]) {
                        s_kpts[s_kcnt++] = static_cast<uint16_t>(blk_y);
                    } else {
                        for (int i = 0; i < s_cnt && s_kcnt == 0; i++) {
                            int v = s_inlist[i];
                            for (int e = d_row_ptr[v]; e < d_row_ptr[v + 1]; e++) {
                                if (d_esid[e] == blk_sid && (d_ey[e] == v || s_in[d_ey[e]])) {
                                    s_kpts[s_kcnt++] = static_cast<uint16_t>(v);
                                    break;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                for (int j = 0; j < s_kcnt; j++) do_rem(s_kpts[j]);
                if (s_kcnt > 0) {
                    int u = s_pick;
                    int ok_local = 1;
                    if (tid == 0) {
                        for (int e = d_row_ptr[u]; e < d_row_ptr[u + 1]; e++) {
                            uint16_t y = d_ey[e];
                            if ((y == u || s_in[y]) && rep[d_esid[e]] >= G) {
                                ok_local = 0;
                                break;
                            }
                        }
                    }
                    int ok_all = __syncthreads_and(ok_local);
                    if (ok_all && !s_in[u]) do_add(u);
                }
                continue;
            }
        }

        if (tid == 0) {
            int kk = 1 + (xorshift32(s_rng) % 3);
            if (it % 300 == 299) kk = 6 + (xorshift32(s_rng) % 10);
            if (kk > s_cnt) kk = s_cnt;
            s_kcnt = 0;
            for (int j = 0; j < kk; j++) {
                uint16_t px = s_inlist[xorshift32(s_rng) % s_cnt];
                bool dup = false;
                for (int u = 0; u < s_kcnt; u++) {
                    if (s_kpts[u] == px) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) s_kpts[s_kcnt++] = px;
            }
        }
        __syncthreads();
        for (int j = 0; j < s_kcnt; j++) do_rem(s_kpts[j]);
    }
}

static bool parse_int_range(const char* s, int lo, int hi, int& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (*end != '\0' || v < lo || v > hi) return false;
    out = static_cast<int>(v);
    return true;
}

static bool verify_b2g_host(int N, int G, const std::vector<int>& A, int& out_max_rep, uint64_t& bad_sum) {
    out_max_rep = 0;
    bad_sum = 0;
    std::unordered_map<uint64_t, int> ver;
    for (size_t i = 0; i < A.size(); i++) {
        if (A[i] < 1 || A[i] > N) return false;
        if (i > 0 && A[i] <= A[i - 1]) return false;
        uint64_t a2 = static_cast<uint64_t>(A[i]) * static_cast<uint64_t>(A[i]);
        for (size_t j = i; j < A.size(); j++) {
            uint64_t sum = a2 + static_cast<uint64_t>(A[j]) * static_cast<uint64_t>(A[j]);
            int c = ++ver[sum];
            if (c > out_max_rep) {
                out_max_rep = c;
                if (c > G && bad_sum == 0) bad_sum = sum;
            }
        }
    }
    return out_max_rep <= G;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <N:1..65535> <G:1..254> <blocks:1..65535> <iters:1..100000000> [init_path|-] [out_path]\n",
                     argv[0]);
        return 2;
    }
    int N = 0, G = 0, blocks = 0, iters = 0;
    if (!parse_int_range(argv[1], 1, 65535, N) ||
        !parse_int_range(argv[2], 1, 254, G) ||
        !parse_int_range(argv[3], 1, 65535, blocks) ||
        !parse_int_range(argv[4], 1, 100000000, iters)) {
        std::fprintf(stderr, "error: invalid numeric argument(s)\n");
        return 2;
    }
    const char* init_path = (argc > 5 && std::strcmp(argv[5], "-") != 0) ? argv[5] : nullptr;
    const char* out_path = (argc > 6) ? argv[6] : nullptr;

    std::vector<uint8_t> h_init(N, 0);
    int has_init = 0;
    if (init_path) {
        std::ifstream fin(init_path);
        if (!fin) {
            std::fprintf(stderr, "error: cannot open warm-start file %s\n", init_path);
            return 2;
        }
        std::vector<int> seed_vals;
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string tok;
            while (iss >> tok) {
                int v = 0;
                if (!parse_int_range(tok.c_str(), 1, N, v)) {
                    std::fprintf(stderr, "error: invalid warm-start token '%s' (expected integer in 1..%d)\n", tok.c_str(), N);
                    return 2;
                }
                if (h_init[v - 1]) {
                    std::fprintf(stderr, "error: duplicate root %d in warm-start file %s\n", v, init_path);
                    return 2;
                }
                h_init[v - 1] = 1;
                seed_vals.push_back(v);
            }
        }
        std::sort(seed_vals.begin(), seed_vals.end());
        int seed_max_rep = 0;
        uint64_t bad_sum = 0;
        if (!verify_b2g_host(N, G, seed_vals, seed_max_rep, bad_sum)) {
            std::fprintf(stderr, "error: warm-start seed %s violates B_2[%d] (max_rep=%d, offending sum=%llu)\n",
                         init_path, G, seed_max_rep, static_cast<unsigned long long>(bad_sum));
            return 2;
        }
        has_init = !seed_vals.empty() ? 1 : 0;
    }

    // Check shared-memory budget against active device before launching.
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t smem = ((static_cast<size_t>(N) + 3u) & ~size_t(3)) + 3u * static_cast<size_t>(N) * sizeof(uint16_t);
    if (smem > prop.sharedMemPerBlockOptin) {
        std::fprintf(stderr, "error: dynamic shared memory %zu bytes exceeds device limit %zu bytes for N=%d\n",
                     smem, prop.sharedMemPerBlockOptin, N);
        return 2;
    }
    if (smem > prop.sharedMemPerBlock) {
        CUDA_CHECK(cudaFuncSetAttribute(b2g_polish_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
    }

    std::unordered_map<uint64_t, uint32_t> sum_cnt;
    sum_cnt.reserve(static_cast<size_t>(N) * static_cast<size_t>(N) / 2 + 1);
    for (int x = 1; x <= N; x++) {
        uint64_t x2 = static_cast<uint64_t>(x) * static_cast<uint64_t>(x);
        for (int y = x; y <= N; y++) sum_cnt[x2 + static_cast<uint64_t>(y) * static_cast<uint64_t>(y)]++;
    }
    std::unordered_map<uint64_t, uint32_t> sum_id;
    uint32_t next_id = 0;
    for (const auto& kv : sum_cnt) {
        if (static_cast<int>(kv.second) > G) sum_id[kv.first] = next_id++;
    }
    if (next_id > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "error: tracked sum count %u exceeds int range\n", next_id);
        return 2;
    }
    int num_sums = static_cast<int>(next_id);

    std::vector<std::vector<Edge>> adj(N);
    for (int x = 1; x <= N; x++) {
        uint64_t x2 = static_cast<uint64_t>(x) * static_cast<uint64_t>(x);
        for (int y = x; y <= N; y++) {
            auto it = sum_id.find(x2 + static_cast<uint64_t>(y) * static_cast<uint64_t>(y));
            if (it != sum_id.end()) {
                adj[x - 1].push_back({static_cast<uint16_t>(y - 1), it->second});
                if (x != y) adj[y - 1].push_back({static_cast<uint16_t>(x - 1), it->second});
            }
        }
    }
    std::vector<int> h_rp(N + 1, 0);
    std::vector<uint16_t> h_ey;
    std::vector<uint32_t> h_es;
    for (int i = 0; i < N; i++) {
        if (h_ey.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            std::fprintf(stderr, "error: CSR edge list exceeds int range\n");
            return 2;
        }
        h_rp[i] = static_cast<int>(h_ey.size());
        for (const auto& e : adj[i]) {
            h_ey.push_back(e.y);
            h_es.push_back(e.sid);
        }
    }
    h_rp[N] = static_cast<int>(h_ey.size());

    int *d_rp = nullptr, *d_bsz = nullptr;
    uint16_t* d_ey = nullptr;
    uint32_t* d_es = nullptr;
    uint8_t *d_init = nullptr, *d_rep = nullptr, *d_bset = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rp, static_cast<size_t>(N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ey, std::max<size_t>(1, h_ey.size()) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_es, std::max<size_t>(1, h_es.size()) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_init, static_cast<size_t>(N)));
    CUDA_CHECK(cudaMalloc(&d_rep, static_cast<size_t>(blocks) * static_cast<size_t>(std::max(1, num_sums))));
    CUDA_CHECK(cudaMalloc(&d_bsz, static_cast<size_t>(blocks) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bset, static_cast<size_t>(blocks) * static_cast<size_t>(N)));

    CUDA_CHECK(cudaMemcpy(d_rp, h_rp.data(), static_cast<size_t>(N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (!h_ey.empty()) {
        CUDA_CHECK(cudaMemcpy(d_ey, h_ey.data(), h_ey.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_init, h_init.data(), static_cast<size_t>(N), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bsz, 0, static_cast<size_t>(blocks) * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_bset, 0, static_cast<size_t>(blocks) * static_cast<size_t>(N)));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    b2g_polish_kernel<<<blocks, 128, smem>>>(
        N, G, num_sums, d_rp, d_ey, d_es, d_init, has_init, d_rep, iters,
        987654321U ^ static_cast<uint32_t>(N * 13 + G), d_bsz, d_bset);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    std::vector<int> h_szs(blocks, 0);
    CUDA_CHECK(cudaMemcpy(h_szs.data(), d_bsz, static_cast<size_t>(blocks) * sizeof(int), cudaMemcpyDeviceToHost));
    int best_bid = 0;
    for (int b = 1; b < blocks; b++) {
        if (h_szs[b] > h_szs[best_bid]) best_bid = b;
    }
    std::vector<uint8_t> h_set(N, 0);
    CUDA_CHECK(cudaMemcpy(h_set.data(), d_bset + static_cast<size_t>(best_bid) * N, static_cast<size_t>(N),
                          cudaMemcpyDeviceToHost));

    std::vector<int> A;
    for (int i = 0; i < N; i++) {
        if (h_set[i] != 0 && h_set[i] != 1) {
            std::fprintf(stderr, "error: corrupted non-binary mask byte %u at index %d\n", h_set[i], i);
            return 1;
        }
        if (h_set[i] == 1) A.push_back(i + 1);
    }
    if (static_cast<int>(A.size()) != h_szs[best_bid] || A.empty()) {
        std::fprintf(stderr, "error: cardinality mismatch (mask=%zu, reported=%d)\n", A.size(), h_szs[best_bid]);
        return 1;
    }

    int max_rep = 0;
    uint64_t bad_sum = 0;
    bool ok = verify_b2g_host(N, G, A, max_rep, bad_sum);
    if (!ok) {
        std::fprintf(stderr, "FAIL: returned set violates B_2[%d] (max_rep=%d, offending sum=%llu)\n",
                     G, max_rep, static_cast<unsigned long long>(bad_sum));
        return 1;
    }

    double ratio_scale = 0.0;
    if (N > 1) {
        double scale = std::pow(static_cast<double>(N), 2.0 * G / (2.0 * G + 1.0)) *
                       std::pow(std::log(static_cast<double>(N)), (2.0 - 2.0 * G) / (2.0 * G + 1.0));
        ratio_scale = static_cast<double>(A.size()) / scale;
    }
    std::printf("POLISHED B_2[%d] in {1^2..%d^2} (%.2fs): BEST |A| = %zu (|A|/N=%.4f, |A|/scale=%.3f) | exact max_rep=%d (<= %d PASS)\n",
                G, N, ms / 1000.0f, A.size(), static_cast<double>(A.size()) / N, ratio_scale, max_rep, G);

    if (out_path) {
        FILE* fp = std::fopen(out_path, "w");
        if (!fp) {
            std::fprintf(stderr, "error: failed to open %s for writing\n", out_path);
            return 1;
        }
        if (std::fprintf(fp, "# B_2[%d] in {1^2..%d^2} |A|=%zu exact_max_rep=%d\n", G, N, A.size(), max_rep) < 0) {
            std::fclose(fp);
            return 1;
        }
        for (size_t i = 0; i < A.size(); i++) {
            if (std::fprintf(fp, "%d%s", A[i], (i + 1 == A.size() ? "\n" : " ")) < 0) {
                std::fclose(fp);
                return 1;
            }
        }
        if (std::fclose(fp) != 0) {
            std::fprintf(stderr, "error: failed closing %s\n", out_path);
            return 1;
        }
    }
    return 0;
}
