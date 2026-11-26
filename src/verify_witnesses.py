#!/usr/bin/env python3
"""
Standalone Zero-Dependency Verifier for B_2[g] Subsets of the First N Squares {1^2..N^2}.
Matches Bosio, Riblet & Tarr (arXiv:2607.02728, Section 2):
  A subset A subseteq {1..N} is a B_2[g] set of squares iff every integer m has at most g
  unordered representations m = a^2 + b^2 with a, b in A and a <= b (diagonal a = b INCLUDED).

Validates:
  1. Built-in negative regression test: {1, 5, 7} at g=1 MUST fail (1^2 + 7^2 = 5^2 + 5^2 = 50).
  2. Every witness file in witnesses/ (filename, header metadata, strict ascending roots in 1..N,
     exact cardinality, exact diagonal-inclusive sum histogram, max_rep <= g).
  3. Every row in exact_optima/*.json (if present) — exact witness legality + cross-checks
     with an independent conflict-hitting-set infeasibility prover on small/medium N!
"""
from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
import json
import os
import re
import sys


def verify_b2g_set(N: int, g: int, roots: list[int]) -> tuple[bool, int, tuple[int, list[tuple[int, int]]] | None]:
    if any(not isinstance(x, int) or x < 1 or x > N for x in roots):
        return False, -1, None
    if any(roots[i] <= roots[i - 1] for i in range(1, len(roots))):
        return False, -1, None
    pairs_by_sum: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, a in enumerate(roots):
        a2 = a * a
        for j in range(i, len(roots)):
            b = roots[j]
            pairs_by_sum[a2 + b * b].append((a, b))
    max_rep = 0
    offending = None
    for s, plist in pairs_by_sum.items():
        c = len(plist)
        if c > max_rep:
            max_rep = c
        if c > g and offending is None:
            offending = (s, plist)
    return (max_rep <= g), max_rep, offending


def parse_and_verify_witness_file(path: str) -> dict:
    fname = os.path.basename(path)
    m = re.match(r"^b2g_(\d+)_(\d+)_v3\.txt$", fname)
    if not m:
        raise ValueError(f"Unexpected witness filename format: {fname}")
    N_fn, g_fn = int(m.group(1)), int(m.group(2))

    with open(path, "r", encoding="utf-8") as fp:
        lines = [ln.strip() for ln in fp if ln.strip()]
    if len(lines) != 2 or not lines[0].startswith("#"):
        raise ValueError(f"{fname}: expected 1 header comment + 1 root line, got {len(lines)} lines")

    hm = re.match(r"^# B_2\[(\d+)\] in \{1\^2\.\.(\d+)\^2\} \|A\|=(\d+) exact_max_rep=(\d+)$", lines[0])
    if not hm:
        raise ValueError(f"{fname}: malformed header: {lines[0]}")
    g_hdr, N_hdr, card_hdr, maxrep_hdr = map(int, hm.groups())
    if (N_fn, g_fn) != (N_hdr, g_hdr):
        raise ValueError(f"{fname}: filename (N={N_fn}, g={g_fn}) != header (N={N_hdr}, g={g_hdr})")

    roots = [int(tok) for tok in lines[1].split()]
    if len(roots) != card_hdr:
        raise ValueError(f"{fname}: cardinality {len(roots)} != header |A|={card_hdr}")

    ok, max_rep, offending = verify_b2g_set(N_fn, g_fn, roots)
    if not ok:
        raise ValueError(f"{fname}: FAILED B_2[{g_fn}] check! offending sum={offending}")
    if max_rep != maxrep_hdr:
        raise ValueError(f"{fname}: actual max_rep={max_rep} != header exact_max_rep={maxrep_hdr}")

    return {"file": fname, "N": N_fn, "g": g_fn, "size": len(roots), "max_rep": max_rep}


def independent_hitting_set_exists(N: int, g: int, target_size: int) -> tuple[bool, list[int] | None]:
    """
    Completely independent exact solver via minimum hitting set of (g+1)-collision hyperedges.
    Returns (True, witness) iff a B_2[g] subset of {1..N} of size target_size exists; else (False, None).
    """
    budget = N - target_size
    if budget < 0:
        return False, None
    by_sum: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for a in range(1, N + 1):
        a2 = a * a
        for b in range(a, N + 1):
            by_sum[a2 + b * b].append((a, b))
    # Minimal forbidden vertex-set bitmasks: union of any g+1 distinct representations of the same sum.
    raw_edges = set()
    for plist in by_sum.values():
        if len(plist) > g:
            for comb in combinations(plist, g + 1):
                mask = 0
                for a, b in comb:
                    mask |= (1 << (a - 1)) | (1 << (b - 1))
                raw_edges.add(mask)
    # Remove supersets (subsumption)
    edges = []
    for e in sorted(raw_edges, key=lambda x: x.bit_count()):
        if not any((prev & e) == prev for prev in edges):
            edges.append(e)

    def cover(rem: list[int], protected: int, deleted: int, rem_budget: int) -> int | None:
        if not rem:
            return deleted
        if rem_budget == 0:
            return None
        packed = 0
        packing = 0
        best_w = 10**9
        best_edges = []
        freq: Counter[int] = Counter()
        for e in rem:
            avail = e & ~protected
            if avail == 0:
                return None
            w = avail.bit_count()
            if w == 1:
                return cover([f for f in rem if not (f & avail)], protected, deleted | avail, rem_budget - 1)
            if not (avail & packed):
                packed |= avail
                packing += 1
                if packing > rem_budget:
                    return None
            if w < best_w:
                best_w = w
                best_edges = [avail]
            elif w == best_w:
                best_edges.append(avail)
            tmp = avail
            while tmp:
                b = tmp & -tmp
                freq[b] += 1
                tmp ^= b
        if sum(sorted(freq.values(), reverse=True)[:rem_budget]) < len(rem):
            return None

        def score_edge(e_mask: int) -> int:
            s = 0
            tmp = e_mask
            while tmp:
                b = tmp & -tmp
                s += freq[b]
                tmp ^= b
            return s

        pick = max(best_edges, key=score_edge)
        bits = []
        tmp = pick
        while tmp:
            b = tmp & -tmp
            bits.append((freq[b], b))
            tmp ^= b
        bits.sort(reverse=True)
        for _, b in bits:
            res = cover([f for f in rem if not (f & b)], protected, deleted | b, rem_budget - 1)
            if res is not None:
                return res
            protected |= b
        return None

    del_mask = cover(edges, 0, 0, budget)
    if del_mask is None:
        return False, None
    witness = [i for i in range(1, N + 1) if not ((del_mask >> (i - 1)) & 1)]
    ok, _, _ = verify_b2g_set(N, g, witness)
    assert ok and len(witness) >= target_size
    return True, witness[:target_size]


def main() -> int:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Negative regression check (diagonal collision 1^2 + 7^2 == 5^2 + 5^2 == 50)
    ok_neg, max_rep_neg, off_neg = verify_b2g_set(7, 1, [1, 5, 7])
    if ok_neg or max_rep_neg != 2 or off_neg is None or off_neg[0] != 50:
        print(f"FAIL: negative regression test {{1,5,7}} did not catch sum=50! got {(ok_neg, max_rep_neg, off_neg)}", file=sys.stderr)
        return 1
    print("[PASS] Negative regression test {1, 5, 7} at g=1 caught diagonal collision 1^2+7^2 = 5^2+5^2 = 50")

    # 2. Verify all GPU construction witnesses
    wit_dir = os.path.join(root_dir, "witnesses")
    files = sorted(f for f in os.listdir(wit_dir) if f.endswith(".txt"))
    if not files:
        print("FAIL: no witness files found in witnesses/", file=sys.stderr)
        return 1
    for fn in files:
        info = parse_and_verify_witness_file(os.path.join(wit_dir, fn))
        print(f"[PASS] {info['file']:22s} | g={info['g']}, N={info['N']:4d} | |A|={info['size']:3d} | exact max_rep={info['max_rep']}")

    # 3. Verify exact JSON tables (and cross-check hitting-set optimality up to N=40 for g=1, N=50 for g=2!)
    exact_dir = os.path.join(root_dir, "data")
    if os.path.isdir(exact_dir):
        for fn in sorted(os.listdir(exact_dir)):
            if not fn.endswith(".json"):
                continue
            rows = json.load(open(os.path.join(exact_dir, fn), "r", encoding="utf-8"))
            checked_hs = 0
            for row in rows:
                N, g, opt, wit = row["N"], row["g"], row["exact_max"], row["witness"]
                if len(wit) != opt:
                    raise ValueError(f"{fn}: N={N} g={g} witness len {len(wit)} != exact_max {opt}")
                ok, mr, off = verify_b2g_set(N, g, wit)
                if not ok:
                    raise ValueError(f"{fn}: N={N} g={g} witness illegal: {off}")
                # Independent hitting-set infeasibility proof for (opt + 1)
                if (g == 1 and N <= 40) or (g == 2 and N <= 50) or (g >= 3 and N <= 50):
                    ex, _ = independent_hitting_set_exists(N, g, opt + 1)
                    if ex:
                        raise ValueError(f"{fn}: N={N} g={g} independent solver found size {opt + 1} > {opt}!")
                    checked_hs += 1
            print(f"[PASS] {fn}: verified {len(rows)} exact witnesses + {checked_hs} independent hitting-set upper-bound proofs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
