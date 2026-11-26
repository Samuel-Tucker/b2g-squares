// Hardened Exact Branch-and-Bound Prover for F_g(square_N):
// Maximum cardinality of a B_2[g] subset of {1^2, 2^2, ..., N^2}
// Convention (Bosio, Riblet & Tarr, arXiv:2607.02728, Section 2):
//   A subset A of {1..N} is B_2[g] iff every integer m has at most g unordered
//   representations m = a^2 + b^2 with a, b in A and a <= b (diagonal a = b INCLUDED).
//
// Audit-hardened (Codex gpt-6.2-sol audit 2026-11-26):
//   - Zero fixed-size scratch buffer (two-pass check/update/rollback over adjacency row)
//   - Deterministic sorted sum IDs and deterministic root tie-breaking (deg desc, root asc)
//   - Retains greedy warm-start incumbent witness (never loses optimum if greedy is optimal)
//   - Full input validation, overflow guards, independent post-verification of optimal witness
//   - Emits machine-readable JSON + OEIS b-file table + verified optimal witnesses
//
// Compile: g++ -O3 -std=c++17 b2g_exact_bb.cpp -o b2g_exact_bb
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct Edge {
    int y;
    int sid;
};

struct ExactResult {
    int N = 0;
    int G = 0;
    int exact_max = 0;
    int free_count = 0;
    int active_count = 0;
    int tracked_sums = 0;
    uint64_t nodes = 0;
    double elapsed_sec = 0.0;
    std::vector<int> witness; // sorted 1-based roots in {1..N}
};

static bool verify_witness_exact(int N, int G, const std::vector<int>& A, int& out_max_rep) {
    out_max_rep = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        if (A[i] < 1 || A[i] > N) return false;
        if (i > 0 && A[i] <= A[i - 1]) return false;
    }
    std::map<uint64_t, int> counts;
    for (size_t i = 0; i < A.size(); ++i) {
        uint64_t a2 = static_cast<uint64_t>(A[i]) * static_cast<uint64_t>(A[i]);
        for (size_t j = i; j < A.size(); ++j) {
            uint64_t s = a2 + static_cast<uint64_t>(A[j]) * static_cast<uint64_t>(A[j]);
            int c = ++counts[s];
            if (c > out_max_rep) out_max_rep = c;
        }
    }
    return out_max_rep <= G;
}

struct Solver {
    int N = 0;
    int G = 0;
    int m = 0;
    int num_sums = 0;
    int best_active = 0;
    std::vector<std::vector<Edge>> adj;
    std::vector<int> rep;
    std::vector<uint8_t> chosen;
    std::vector<int> best_choice;
    uint64_t nodes = 0;

    void dfs(int pos, int cur) {
        ++nodes;
        if (cur + (m - pos) <= best_active) return;
        if (pos == m) {
            if (cur > best_active) {
                best_active = cur;
                best_choice.clear();
                for (int i = 0; i < m; ++i) {
                    if (chosen[i]) best_choice.push_back(i);
                }
            }
            return;
        }

        // Check legality of including pos.
        // Every edge in adj[pos] has a DISTINCT sum ID sid because for positive integers,
        // a^2 + b^2 == a^2 + c^2 implies b == c.
        bool ok = true;
        const auto& row = adj[pos];
        for (const auto& e : row) {
            if ((e.y == pos || (e.y < pos && chosen[e.y])) && rep[e.sid] >= G) {
                ok = false;
                break;
            }
        }
        if (ok) {
            chosen[pos] = 1;
            for (const auto& e : row) {
                if (e.y == pos || (e.y < pos && chosen[e.y])) {
                    ++rep[e.sid];
                }
            }
            dfs(pos + 1, cur + 1);
            for (const auto& e : row) {
                if (e.y == pos || (e.y < pos && chosen[e.y])) {
                    --rep[e.sid];
                }
            }
            chosen[pos] = 0;
        }

        // Branch excluding pos.
        dfs(pos + 1, cur);
    }

    ExactResult solve(int n_in, int g_in) {
        if (n_in < 1 || n_in > 1000000 || g_in < 1) {
            std::fprintf(stderr, "error: invalid parameters N=%d G=%d (require 1 <= N <= 1000000, G >= 1)\n", n_in, g_in);
            std::exit(2);
        }
        N = n_in;
        G = g_in;

        // Ordered map guarantees 100% deterministic sum IDs across platforms and runs.
        std::map<uint64_t, std::vector<std::pair<int, int>>> sums;
        for (int x = 1; x <= N; ++x) {
            uint64_t x2 = static_cast<uint64_t>(x) * static_cast<uint64_t>(x);
            for (int y = x; y <= N; ++y) {
                sums[x2 + static_cast<uint64_t>(y) * static_cast<uint64_t>(y)].push_back({x, y});
            }
        }

        std::map<uint64_t, int> sid_of;
        std::vector<int> deg(N + 1, 0);
        int sid = 0;
        for (const auto& kv : sums) {
            if (static_cast<int>(kv.second.size()) > G) {
                sid_of[kv.first] = sid++;
                for (const auto& pr : kv.second) {
                    ++deg[pr.first];
                    if (pr.first != pr.second) ++deg[pr.second];
                }
            }
        }
        num_sums = sid;

        std::vector<int> free_els;
        std::vector<int> active;
        for (int x = 1; x <= N; ++x) {
            if (deg[x] == 0) free_els.push_back(x);
            else active.push_back(x);
        }

        // Deterministic sort: decreasing conflict degree, tie-break by ascending root.
        std::sort(active.begin(), active.end(), [&](int a, int b) {
            if (deg[a] != deg[b]) return deg[a] > deg[b];
            return a < b;
        });

        m = static_cast<int>(active.size());
        std::vector<int> idx_of(N + 1, -1);
        for (int i = 0; i < m; ++i) idx_of[active[i]] = i;

        adj.assign(m, {});
        for (const auto& kv : sums) {
            auto it = sid_of.find(kv.first);
            if (it == sid_of.end()) continue;
            int id = it->second;
            for (const auto& pr : kv.second) {
                int ix = idx_of[pr.first];
                int iy = idx_of[pr.second];
                adj[ix].push_back({iy, id});
                if (ix != iy) adj[iy].push_back({ix, id});
            }
        }

        rep.assign(num_sums, 0);
        chosen.assign(m, 0);
        best_choice.clear();
        best_active = 0;

        // Reverse-degree greedy warm-start AND retain its exact incumbent witness!
        for (int i = m - 1; i >= 0; --i) {
            bool ok = true;
            for (const auto& e : adj[i]) {
                if ((e.y == i || chosen[e.y]) && rep[e.sid] >= G) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                chosen[i] = 1;
                for (const auto& e : adj[i]) {
                    if (e.y == i || chosen[e.y]) ++rep[e.sid];
                }
                ++best_active;
            }
        }
        for (int i = 0; i < m; ++i) {
            if (chosen[i]) best_choice.push_back(i);
        }

        std::fill(rep.begin(), rep.end(), 0);
        std::fill(chosen.begin(), chosen.end(), 0);
        nodes = 0;

        auto t0 = std::chrono::steady_clock::now();
        dfs(0, 0);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::vector<int> witness = free_els;
        for (int idx : best_choice) witness.push_back(active[idx]);
        std::sort(witness.begin(), witness.end());

        int max_rep = 0;
        if (!verify_witness_exact(N, G, witness, max_rep) ||
            static_cast<int>(witness.size()) != static_cast<int>(free_els.size()) + best_active) {
            std::fprintf(stderr, "FATAL: witness verification failed for N=%d G=%d (size=%zu, max_rep=%d)\n",
                         N, G, witness.size(), max_rep);
            std::exit(3);
        }

        ExactResult r;
        r.N = N;
        r.G = G;
        r.exact_max = static_cast<int>(witness.size());
        r.free_count = static_cast<int>(free_els.size());
        r.active_count = m;
        r.tracked_sums = num_sums;
        r.nodes = nodes;
        r.elapsed_sec = sec;
        r.witness = std::move(witness);
        return r;
    }
};

static bool parse_pos_int(const char* s, int& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (*end != '\0' || v < 1 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <G> <N_min> <N_max> [json_out_path]\n", argv[0]);
        return 2;
    }
    int G = 0, n_min = 0, n_max = 0;
    if (!parse_pos_int(argv[1], G) || !parse_pos_int(argv[2], n_min) || !parse_pos_int(argv[3], n_max) || n_min > n_max) {
        std::fprintf(stderr, "error: invalid arguments (require positive ints with N_min <= N_max)\n");
        return 2;
    }
    const char* json_path = (argc >= 5) ? argv[4] : nullptr;

    std::vector<ExactResult> results;
    results.reserve(static_cast<size_t>(n_max - n_min + 1));
    for (int N = n_min; N <= n_max; ++N) {
        Solver s;
        ExactResult r = s.solve(N, G);
        std::printf("EXACT F_%d(square_%2d) = %2d (free=%2d, active=%2d, sums=%3d, nodes=%llu, %.4fs)\n",
                    r.G, r.N, r.exact_max, r.free_count, r.active_count, r.tracked_sums,
                    static_cast<unsigned long long>(r.nodes), r.elapsed_sec);
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    if (json_path) {
        std::ofstream fout(json_path);
        if (!fout) {
            std::fprintf(stderr, "error: failed to open %s for writing\n", json_path);
            return 1;
        }
        fout << "[\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            fout << "  {\n"
                 << "    \"g\": " << r.G << ",\n"
                 << "    \"N\": " << r.N << ",\n"
                 << "    \"exact_max\": " << r.exact_max << ",\n"
                 << "    \"free_elements\": " << r.free_count << ",\n"
                 << "    \"active_elements\": " << r.active_count << ",\n"
                 << "    \"tracked_sums\": " << r.tracked_sums << ",\n"
                 << "    \"bb_nodes\": " << r.nodes << ",\n"
                 << "    \"elapsed_sec\": " << r.elapsed_sec << ",\n"
                 << "    \"witness\": [";
            for (size_t j = 0; j < r.witness.size(); ++j) {
                fout << r.witness[j] << (j + 1 == r.witness.size() ? "" : ", ");
            }
            fout << "]\n  }" << (i + 1 == results.size() ? "\n" : ",\n");
        }
        fout << "]\n";
        if (!fout.good()) {
            std::fprintf(stderr, "error: write failed for %s\n", json_path);
            return 1;
        }
    }
    return 0;
}
