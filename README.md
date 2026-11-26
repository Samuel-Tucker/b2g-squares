# Exact Global Optima & Verified Finite Tables for $B_2[g]$ Subsets of the First $N$ Squares (`arXiv:2607.02728`)

Exact branch-and-bound optima, independent minimum-hitting-set proofs, OEIS-style sequence tables, and machine-verified GPU constructions for **$B_2[g]$ subsets of $\square_N = \{1^2, 2^2, \dots, N^2\}$**, accompanying the asymptotic theorem of Bosio, Riblet, and Tarr (*Large $B_2[g]$ subsets of the first squares*, `arXiv:2607.02728`, July 2026).

## Mathematical Convention (`arXiv:2607.02728` §2)

A subset $A \subseteq \{1, 2, \dots, N\}$ defines a $B_2[g]$ subset of $\square_N$ iff every integer $m$ has **at most $g$ unordered representations**
$$m = a^2 + b^2 \quad (a, b \in A,\; a \le b),$$
with **diagonal sums $a = b$ included**. Write $F_g(\square_N) := \max \{|A| : A \subseteq \{1,\dots,N\} \text{ is } B_2[g]\}$. For $g = 1$, these are Sidon subsets of the first $N$ squares.

## What Is Included

1. **Dual-Verified Exact Global Optima for ALL $N = 1 \dots 50$ ($g = 1, 2, 3$):**
   - `data/exact_b2_g1_N1_50.json`, `data/exact_b2_g2_N1_50.json`, `data/exact_b2_g3_N1_50.json`: Every row includes `exact_max`, `free_elements`, `active_elements`, `tracked_sums`, exact branch-and-bound node count, wall-clock time, and a sorted optimal witness set.
   - `data/oeis_F1_squares_1_50.txt`, `data/oeis_F2_squares_1_50.txt`, `data/oeis_F3_squares_1_50.txt`: OEIS-format `n a(n)` tables.
   - **Two completely independent exact solvers agree on 150/150 entries:**
     1. Direct conflict-degree branch-and-bound (`src/b2g_exact_bb.cpp`, zero fixed buffers, deterministic tie-breaking, exact post-verification).
     2. Minimum hitting set over $(g+1)$-collision hyperedges (`src/b2g_hitting_set_exact.cpp`, solves $F_1(\square_{50}) = 26$ in `1.28 s`, $F_2(\square_{50}) = 41$ in `1.5 ms`, $F_3(\square_{50}) = 47$ in `0.2 ms`).
2. **13 Machine-Verified Large-$N$ Constructions (`witnesses/b2g_*_v3.txt`):**
   - Built with `src/b2g_squares_v3_polish.cu` (RTX 3090 cooperative greedy-fill + single-blocker 1-for-2 swap + k-kick heuristic; fail-closed CUDA error handling and warm-start verification).
   - Every witness is deterministically verified on CPU by `src/verify_witnesses.py` (standard library only).

| $g$ | $N$ | Verified Construction $|A|$ | Density $|A|/N$ | $|A| / \text{scale}_{g}(N)$ | Status |
|---:|---:|---:|---:|---:|---|
| 1 | 50 | **26** | 52.00% | 1.916 | **EXACT GLOBAL OPTIMUM** |
| 1 | 100 | **42** | 42.00% | 1.949 | Verified construction (`max_rep = 1`) |
| 1 | 200 | **68** | 34.00% | 1.988 | Verified construction (`max_rep = 1`) |
| 1 | 500 | **124** | 24.80% | 1.968 | Verified construction (`max_rep = 1`) |
| 1 | 1000 | **190** | 19.00% | 1.900 | Verified construction (`max_rep = 1`) |
| 1 | 2000 | **291** | 14.55% | 1.833 | Verified construction (`max_rep = 1`) |
| 1 | 3000 | **368** | 12.27% | 1.769 | Verified construction (`max_rep = 1`) |
| 2 | 200 | **119** | 59.50% | 3.345 | Verified construction (`max_rep = 2`) |
| 2 | 500 | **233** | 46.60% | 3.354 | Verified construction (`max_rep = 2`) |
| 2 | 1000 | **389** | 38.90% | 3.355 | Verified construction (`max_rep = 2`) |
| 2 | 2000 | **626** | 31.30% | 3.222 | Verified construction (`max_rep = 2`) |
| 3 | 500 | **309** | 61.80% | 4.265 | Verified construction (`max_rep = 3`) |
| 3 | 1000 | **516** | 51.60% | 4.177 | Verified construction (`max_rep = 3`) |

*(Here $\text{scale}_g(N) := N^{2g/(2g+1)} (\log N)^{(2-2g)/(2g+1)}$ is the bare scale function in Theorem 1.1 of `arXiv:2607.02728`, which establishes an asymptotic lower bound with an unspecified $g$-dependent constant.)*

## Quick Verification

```bash
# 1. Verify all 13 GPU witnesses, exact JSON tables, negative diagonal test {1,5,7}, and hitting-set upper bounds
python3 src/verify_witnesses.py

# 2. Independently prove ALL 150 exact optima (g=1,2,3; N=1..50) in ~5 seconds via minimum hitting set
g++ -O3 -std=c++17 src/b2g_hitting_set_exact.cpp -o b2g_hs
./b2g_hs 1 1 50 && ./b2g_hs 2 1 50 && ./b2g_hs 3 1 50

# 3. Direct branch-and-bound prover (e.g., g=2 for N=1..50 in ~1s)
g++ -O3 -std=c++17 src/b2g_exact_bb.cpp -o b2g_exact_bb
./b2g_exact_bb 2 1 50 data/repro_g2.json
```

## Audit Trail

Audited independently by Codex (`gpt-6.2-sol`, read-only) on 26 November 2026: fixed-size scratch buffer eliminated, greedy incumbent witness retained, fail-closed CUDA error/warm-start checks added, and all 150 exact table entries cross-verified across two independent exact algorithms.

## Licence

MIT License.
