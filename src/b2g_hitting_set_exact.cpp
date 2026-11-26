// Independent Exact Hitting-Set Prover/Verifier for B_2[g] Subsets of {1^2..N^2} (N <= 64).
// Completely independent algorithm from b2g_exact_bb.cpp:
//   Formulates the problem as minimum hitting set over minimal (g+1)-collision hyperedges
//   (unions of g+1 distinct unordered pairs {a,b} with identical a^2 + b^2, a <= b included).
//   Uses unit propagation, disjoint-packing lower bound, degree-sum upper bound, and branching
//   on highest-frequency vertex in a minimum-width active hyperedge.
//
// Compile: g++ -O3 -std=c++17 b2g_hitting_set_exact.cpp -o b2g_hitting_set_exact
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>

static void gen_combs(const std::vector<std::pair<int, int>>& plist, int need, int start,
                      uint64_t mask, std::vector<uint64_t>& out) {
    if (need == 0) {
        out.push_back(mask);
        return;
    }
    int n = static_cast<int>(plist.size());
    for (int i = start; i <= n - need; ++i) {
        uint64_t m2 = mask | (1ULL << (plist[i].first - 1)) | (1ULL << (plist[i].second - 1));
        gen_combs(plist, need - 1, i + 1, m2, out);
    }
}

struct HittingSetSolver {
    uint64_t calls = 0;

    bool cover(const std::vector<uint64_t>& rem, uint64_t prot, uint64_t del, int budget, uint64_t& out_del) {
        ++calls;
        if (rem.empty()) {
            out_del = del;
            return true;
        }
        if (budget <= 0) return false;

        uint64_t packed = 0;
        int packing = 0;
        int best_w = 100;
        std::vector<uint64_t> best_edges;
        int freq[64] = {0};

        for (uint64_t e : rem) {
            uint64_t avail = e & ~prot;
            if (avail == 0) return false;
            int w = __builtin_popcountll(avail);
            if (w == 1) {
                std::vector<uint64_t> next_rem;
                next_rem.reserve(rem.size());
                for (uint64_t f : rem) if (!(f & avail)) next_rem.push_back(f);
                return cover(next_rem, prot, del | avail, budget - 1, out_del);
            }
            if (!(avail & packed)) {
                packed |= avail;
                ++packing;
                if (packing > budget) return false;
            }
            if (w < best_w) {
                best_w = w;
                best_edges.clear();
                best_edges.push_back(avail);
            } else if (w == best_w) {
                best_edges.push_back(avail);
            }
            uint64_t tmp = avail;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                ++freq[b];
                tmp &= tmp - 1;
            }
        }

        // Top-budget degree sum lower bound
        int top[64], nt = 0;
        for (int b = 0; b < 64; ++b) if (freq[b] > 0) top[nt++] = freq[b];
        std::sort(top, top + nt, std::greater<int>());
        int max_cover = 0;
        for (int i = 0; i < budget && i < nt; ++i) max_cover += top[i];
        if (max_cover < static_cast<int>(rem.size())) return false;

        // Pick minimum-width edge maximizing sum of vertex frequencies
        uint64_t pick = best_edges[0];
        int best_score = -1;
        for (uint64_t e : best_edges) {
            int sc = 0;
            uint64_t tmp = e;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                sc += freq[b];
                tmp &= tmp - 1;
            }
            if (sc > best_score) {
                best_score = sc;
                pick = e;
            }
        }

        // Branch on vertices of pick in decreasing frequency order
        std::vector<std::pair<int, int>> bits;
        uint64_t tmp = pick;
        while (tmp) {
            int b = __builtin_ctzll(tmp);
            bits.push_back({freq[b], b});
            tmp &= tmp - 1;
        }
        std::sort(bits.begin(), bits.end(), std::greater<std::pair<int, int>>());

        for (const auto& pr : bits) {
            uint64_t bm = 1ULL << pr.second;
            std::vector<uint64_t> next_rem;
            next_rem.reserve(rem.size());
            for (uint64_t f : rem) if (!(f & bm)) next_rem.push_back(f);
            if (cover(next_rem, prot, del | bm, budget - 1, out_del)) return true;
            prot |= bm;
        }
        return false;
    }

    int solve_exact(int N, int G, uint64_t& best_keep_mask, uint64_t& total_calls) {
        std::map<uint64_t, std::vector<std::pair<int, int>>> by_sum;
        for (int a = 1; a <= N; ++a) {
            uint64_t a2 = static_cast<uint64_t>(a) * a;
            for (int b = a; b <= N; ++b) by_sum[a2 + static_cast<uint64_t>(b) * b].push_back({a, b});
        }
        std::vector<uint64_t> raw;
        for (const auto& kv : by_sum) {
            if (static_cast<int>(kv.second.size()) > G) {
                gen_combs(kv.second, G + 1, 0, 0ULL, raw);
            }
        }
        std::sort(raw.begin(), raw.end(), [](uint64_t a, uint64_t b) {
            int pa = __builtin_popcountll(a), pb = __builtin_popcountll(b);
            return (pa != pb) ? (pa < pb) : (a < b);
        });
        raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
        std::vector<uint64_t> edges;
        for (uint64_t e : raw) {
            bool subsumed = false;
            for (uint64_t prev : edges) {
                if ((prev & e) == prev) {
                    subsumed = true;
                    break;
                }
            }
            if (!subsumed) edges.push_back(e);
        }

        total_calls = 0;
        for (int budget = 0; budget <= N; ++budget) {
            calls = 0;
            uint64_t del_mask = 0;
            if (cover(edges, 0ULL, 0ULL, budget, del_mask)) {
                total_calls += calls;
                uint64_t full = (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);
                best_keep_mask = full & ~del_mask;
                return N - budget;
            }
            total_calls += calls;
        }
        return 0;
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <G> <N_min:1..64> <N_max:1..64>\n", argv[0]);
        return 2;
    }
    int G = std::atoi(argv[1]), n_min = std::atoi(argv[2]), n_max = std::atoi(argv[3]);
    if (G < 1 || n_min < 1 || n_max > 64 || n_min > n_max) {
        std::fprintf(stderr, "error: require G >= 1, 1 <= N_min <= N_max <= 64\n");
        return 2;
    }
    for (int N = n_min; N <= n_max; ++N) {
        auto t0 = std::chrono::steady_clock::now();
        HittingSetSolver hs;
        uint64_t keep = 0, calls = 0;
        int opt = hs.solve_exact(N, G, keep, calls);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // Independently verify witness legality
        std::vector<int> A;
        for (int i = 0; i < N; ++i) if ((keep >> i) & 1ULL) A.push_back(i + 1);
        std::map<uint64_t, int> cnt;
        int mr = 0;
        for (size_t i = 0; i < A.size(); ++i)
            for (size_t j = i; j < A.size(); ++j)
                mr = std::max(mr, ++cnt[static_cast<uint64_t>(A[i])*A[i] + static_cast<uint64_t>(A[j])*A[j]]);
        if (static_cast<int>(A.size()) != opt || mr > G) {
            std::fprintf(stderr, "FATAL: verification failed at N=%d G=%d\n", N, G);
            return 3;
        }
        std::printf("HS_EXACT F_%d(square_%2d) = %2d (calls=%llu, max_rep=%d, %.4fs)\n",
                    G, N, opt, static_cast<unsigned long long>(calls), mr, sec);
        std::fflush(stdout);
    }
    return 0;
}
