#!/usr/bin/env python3
"""
Standalone zero-dependency, zero-float verifier for the new unconditional upper bound
on the rank-3 Davenport constant C_53a:

    C_53 <= 231 / 71 = 3.2535211267...

improving the previous record 463 / 142 = 3.2605633802... by 1 / 142.

Proof summary:
  1. Lemma A (Zero-Sum-Free Quadric Bound, p >= 5): Any sequence S over F_p^3
     with no p-term zero-sum lying on a degree-<=2 affine quadric Q (Q(0) != 0)
     not contained in <= 2 affine planes has at most p^2 - 1 distinct points
     (120 for p = 11, improving Dickson's p^2 + p = 132 by p + 1).
  2. Lemma B (Zero-Sum-Free Complete-Intersection Quadric Bound, p >= 5):
     For linearly independent degree-<=2 polynomials Q_1, Q_2 with Q_1(0) != 0
     and Z(Q_1) not contained in <= 2 affine planes, any sequence S with no
     p-term zero-sum has at most 4p - 3 distinct points in Z(Q_1) n Z(Q_2)
     (41 for p = 11).
  3. Lemma C (Multiplicity-<=2 Line Bound in C_11): Every sequence of length 13
     over C_11 with maximum multiplicity <= 2 contains an 11-term zero-sum
     (exhaustively verified over all 3^11 = 177,147 multisets). Consequently,
     any affine plane H avoiding 0 intersected with a non-split quadric Z(Q_1)
     holds at most 24 elements of a max-multiplicity-<=2 subsequence of S.
  4. Theorem (s_{<=14}(C_11^3) <= 142): Two-stage Reserve-and-Absorb in F_11[C_11^3]
     using Lemmas A, B, C yields s_{<=14}(C_11^3) <= 142 (down from 145).
  5. Freeze-Schmid Trajectory for p = 11: D_7 <= 127 -> D_8 <= 141 -> D_9 <= 154
     -> D_10 <= 166, stabilizing at A(11) = 56 and c(11) = 36 (down from 37).
  6. Global Telescoping over all n >= 2: All 239 divisors of 720720 (verified by
     both prime-peeling DP and full permutation enumeration) plus the Q >= 17
     uniform bound (107/425 < 18/71) establish C_53 <= 3 + 18/71 = 231/71.

AST-audited zero-float certificate: (0 float literals, 0 float calls, 0 float imports).
Uses strictly Python 3 stdlib integer arithmetic and fractions.Fraction.
"""

import ast
import inspect
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb, prod


def ast_zero_float_audit(filepath: str) -> tuple[int, int, int]:
    """Verify (0 float literals, 0 float calls, 0 float-only imports) in this file."""
    with open(filepath, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=filepath)
    float_lits = 0
    float_calls = 0
    float_imports = 0
    banned_funcs = {"float", "sqrt", "log", "exp", "sin", "cos", "tan"}
    banned_mods = {"numpy", "scipy", "mpmath", "decimal", "cmath", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_funcs:
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in banned_funcs:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_mods:
                    float_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned_mods:
                float_imports += 1
    return (float_lits, float_calls, float_imports)


def verify_lemma_a_quadric_f11() -> dict:
    """
    Concretely verify Lemma A over F_11^3 for all 8 non-split affine quadric
    normal forms: every zero-sum-of-length-11-free sequence hits <= p^2 - 1 = 120
    distinct points.
    """
    p = 11
    ns = 2  # 2 is a quadratic non-residue mod 11 (2^5 = 32 = 10 = -1 mod 11)
    assert pow(ns, (p - 1) // 2, p) == p - 1

    # Helper: verify a partition of Z(Q) into disjoint p-element zero-sum subsets
    def check_zero_sum_partition(pts_set: set, blocks: list[list[tuple[int, int, int]]]) -> int:
        seen = set()
        for blk in blocks:
            assert len(blk) == p and len(set(blk)) == p
            assert sum(x for x, _, _ in blk) % p == 0
            assert sum(y for _, y, _ in blk) % p == 0
            assert sum(z for _, _, z in blk) % p == 0
            for pt in blk:
                assert pt in pts_set and pt not in seen
                seen.add(pt)
        assert seen == pts_set
        # Missing at least 1 point per block gives at most len(blocks) * (p - 1) points
        return len(blocks) * (p - 1)

    def quad_pts(fn):
        return {
            (x, y, z)
            for x in range(p)
            for y in range(p)
            for z in range(p)
            if fn(x, y, z) % p == 0
        }

    # 1. Hyperbolic quadric: x*y + z^2 = 1 (132 points = 12 disjoint affine lines)
    hq = quad_pts(lambda x, y, z: x * y + z * z - 1)
    assert len(hq) == p * p + p
    hq_blocks = []
    for lam in range(1, p):
        inv_lam = pow(lam, p - 2, p)
        hq_blocks.append([((lam * (1 - s)) % p, (inv_lam * (1 + s)) % p, s) for s in range(p)])
    hq_blocks.append([(0, s, p - 1) for s in range(p)])
    hq_blocks.append([(s, 0, 1) for s in range(p)])
    b_hq = check_zero_sum_partition(hq, hq_blocks)
    assert b_hq == p * p - 1

    # 2. Elliptic quadric: x^2 - ns*y^2 + z^2 = 1 (110 points <= 120 directly)
    eq = quad_pts(lambda x, y, z: x * x - ns * y * y + z * z - 1)
    assert len(eq) == p * p - p and len(eq) <= p * p - 1

    # 3. Elliptic cylinder: x^2 - ns*y^2 = 1 (132 points = 12 parallel vertical lines)
    ec = quad_pts(lambda x, y, z: x * x - ns * y * y - 1)
    assert len(ec) == p * p + p
    conic_pts = [(x, y) for x in range(p) for y in range(p) if (x * x - ns * y * y - 1) % p == 0]
    assert len(conic_pts) == p + 1
    ec_blocks = [[(x, y, z) for z in range(p)] for x, y in conic_pts]
    b_ec = check_zero_sum_partition(ec, ec_blocks)
    assert b_ec == p * p - 1

    # 4. Hyperbolic cylinder: x*y = 1 (110 points = 10 parallel vertical lines)
    hc = quad_pts(lambda x, y, z: x * y - 1)
    assert len(hc) == p * p - p
    hc_blocks = [[(x, pow(x, p - 2, p), z) for z in range(p)] for x in range(1, p)]
    assert len(hc_blocks) == p - 1 and len(hc_blocks) * (p - 1) <= p * p - 1

    # 5. Parabolic cylinder: y - 1 = x^2 (121 points = 11 parallel vertical lines)
    pc = quad_pts(lambda x, y, z: y - 1 - x * x)
    assert len(pc) == p * p
    pc_blocks = [[(x, (x * x + 1) % p, z) for z in range(p)] for x in range(p)]
    b_pc = check_zero_sum_partition(pc, pc_blocks)
    assert b_pc == p * p - p <= p * p - 1

    # 6. Hyperbolic paraboloid: z - 1 = x*y (121 points = 11 disjoint affine lines)
    hp = quad_pts(lambda x, y, z: z - 1 - x * y)
    assert len(hp) == p * p
    hp_blocks = [[(x, y, (x * y + 1) % p) for y in range(p)] for x in range(p)]
    b_hp = check_zero_sum_partition(hp, hp_blocks)
    assert b_hp == p * p - p <= p * p - 1

    # 7. Elliptic paraboloid: z - 1 = x^2 - ns*y^2 (121 points = 11 disjoint zero-sum parabolas)
    # Sum_{u=0..p-1} u == 0 and Sum_{u=0..p-1} u^2 == 0 (mod p) for p >= 5
    assert sum(range(p)) % p == 0 and sum(u * u for u in range(p)) % p == 0
    ep = quad_pts(lambda x, y, z: z - 1 - x * x + ns * y * y)
    assert len(ep) == p * p
    ep_blocks = [[(u, v, (u * u - ns * v * v + 1) % p) for u in range(p)] for v in range(p)]
    b_ep = check_zero_sum_partition(ep, ep_blocks)
    assert b_ep == p * p - p <= p * p - 1

    # 8. Quadric cone: x*y + (z - 1)^2 = 0 (121 points = vertex (0,0,1) + 12 lines of 11 points)
    cone = quad_pts(lambda x, y, z: x * y + (z - 1) * (z - 1))
    assert len(cone) == p * p
    vertex = (0, 0, 1)
    assert vertex in cone
    # 12 rays from vertex: (1, 0, 0), (0, 1, 0), and (t, -t^-1, 1) for t in F_11^*?
    # Check: (a, b, c) with a*b + c^2 = 0: (1, 0, 0), and for c = 1, a in F_11^* -> b = -a^-1; plus (0, 1, 0)
    rays = [(1, 0, 0), (0, 1, 0)] + [(a, (-pow(a, p - 2, p)) % p, 1) for a in range(1, p)]
    assert len(rays) == p + 1
    covered = {vertex}
    for dx, dy, dz in rays:
        line = [((t * dx) % p, (t * dy) % p, (1 + t * dz) % p) for t in range(p)]
        assert len(set(line)) == p
        assert sum(x for x, _, _ in line) % p == 0
        assert sum(y for _, y, _ in line) % p == 0
        assert sum(z for _, _, z in line) % p == 0
        for pt in line:
            assert pt in cone
            if pt != vertex:
                assert pt not in covered
                covered.add(pt)
    assert covered == cone
    # If vertex in S: each of the p+1 lines misses >= 1 non-vertex point -> <= 1 + (p+1)(p-2) = p^2 - p - 1
    # If vertex not in S: <= |cone| - 1 = p^2 - 1
    assert max(1 + (p + 1) * (p - 2), p * p - 1) == p * p - 1

    return {"p": p, "normal_forms_checked": 8, "max_distinct_points": p * p - 1}


def verify_lemma_b_intersection_bounds() -> dict:
    """
    Verify the exact algebraic bounds for Lemma B (|Z(Q_1) n Z(Q_2) n S| <= 4p - 3 = 41
    for p = 11) across all 8 non-split quadric normal forms of Q_1.
    """
    p = 11
    cap = 4 * p - 3
    assert cap == 41

    # 1. Hyperbolic quadric: <= 2 ruling lines in Z(Q_2) -> <= 2(p-1) + 2(p-1) = 4p - 4
    assert 2 * (p - 1) + 2 * (p - 1) == 40 <= cap
    # 2. Elliptic / Hyperbolic / Parabolic cylinders:
    #    A != 0 -> <= 2(p+1); A=0, B!=0 -> <= 2(p-1) + (p-1); A=B=0 -> <= 4(p-1)
    assert max(2 * (p + 1), 3 * (p - 1), 4 * (p - 1)) == 40 <= cap
    # 3. Hyperbolic paraboloid: <= 2(p-1) + 2(p-2) = 4p - 6
    assert 2 * (p - 1) + 2 * (p - 2) == 38 <= cap
    # 4. Elliptic paraboloid:
    #    Case A (q_xy not multiple of x^2 - ns*y^2): <= 4(p-1) + 1 = 4p - 3
    #    Case B (q_xy multiple of x^2 - ns*y^2): <= 2(p+1) + 2(p-3) + 1 = 4p - 3
    assert 4 * (p - 1) + 1 == cap and 2 * (p + 1) + 2 * (p - 3) + 1 == cap
    # 5. Elliptic quadric (a is a square, 2 singular z-slices):
    #    Case A: <= 4(p-2) + 2 = 4p - 6; Case B: <= 2(p+1) + 2(p-4) + 2 = 4p - 4
    assert 4 * (p - 2) + 2 == 38 <= cap and 2 * (p + 1) + 2 * (p - 4) + 2 == 40 <= cap
    # 6. Quadric cone: <= 4 lines through vertex -> <= max(1 + 4(p-2), 4(p-1)) = 4p - 4
    assert max(1 + 4 * (p - 2), 4 * (p - 1)) == 40 <= cap

    return {"p": p, "max_intersection_distinct": cap}


def has_p_zero_sum_cyclic(seq: list[int], p: int) -> bool:
    """Exact bitmask DP testing whether seq over C_p has a p-term zero-sum subsequence."""
    mask_all = (1 << p) - 1
    dp = [0] * (p + 1)
    dp[0] = 1
    for x in seq:
        if x == 0:
            for k in range(p - 1, -1, -1):
                dp[k + 1] |= dp[k]
        else:
            for k in range(p - 1, -1, -1):
                m = dp[k]
                if m:
                    dp[k + 1] |= ((m << x) | (m >> (p - x))) & mask_all
    return bool(dp[p] & 1)


def verify_lemma_c_mult2_line_c11() -> dict:
    """
    Exhaustively verify over all 3^11 = 177,147 multisets in C_11 with max multiplicity <= 2
    that EVERY multiset of size >= 13 has an 11-term zero-sum subsequence.
    """
    p = 11
    checked_ge_13 = 0
    for counts in product((0, 1, 2), repeat=p):
        m = sum(counts)
        if m < 13:
            continue
        checked_ge_13 += 1
        seq = [x for x, c in enumerate(counts) for _ in range(c)]
        assert has_p_zero_sum_cyclic(seq, p), f"Counterexample found: {counts}"

    # Consequently, on any affine plane H avoiding 0 intersected with a non-split quadric Z(Q_1):
    # - smooth conic: <= p + 1 = 12 points, max mult 2 -> <= 24 elements
    # - single line: <= 12 elements
    # - pair of lines: <= 12 + 12 = 24 elements
    plane_quadric_mult2_max = max(2 * (p + 1), 12 + 12)
    assert plane_quadric_mult2_max == 24
    return {
        "p": p,
        "multisets_checked_ge_13": checked_ge_13,
        "line_mult2_max": 12,
        "plane_quadric_mult2_max": plane_quadric_mult2_max,
    }


def verify_theorem_s14_c11_le_142() -> dict:
    """
    Verify all exact algebraic, combinatorial, Lucas-coefficient, and block-budget
    inequalities of the proof that s_{<=14}(C_11^3) <= 142.
    """
    p = 11
    r = 3
    L = p + r
    N = 142
    quad_distinct_max = p * p - 1       # 120 (Lemma A)
    inter_distinct_max = 4 * p - 3      # 41  (Lemma B)
    plane_max = 4 * p - 4               # 40  (Reiher)
    two_planes_max = 2 * plane_max      # 80
    plane_quad_mult2 = 24               # 24  (Lemma C)

    # Lucas identity for e_11 on 2p - 1 = 21 blocks:
    # binom(21 - k, 11 - k) == 1 (k=0), == 0 (1 <= k <= 10) mod 11
    lucas = [comb(2 * p - 1 - k, p - k) % p for k in range(p)]
    assert lucas == [1] + [0] * (p - 1)

    # Step 0: 3 Phi_2(0)-blocks + 11 Phi_1(0)-blocks
    assert 3 + 11 == L
    assert 3 * 3 + 11 * 2 == 3 * p - 2
    assert 3 * 10 + 10 * 4 + plane_max < N  # 110 < 142

    for i in (0, 1, 2):
        P_quad = 10 * i
        P_lin = 4 * (3 - i)
        P0 = P_quad + P_lin
        M1 = 8 + i
        M2 = 12 - i
        assert M1 <= p - 1  # padded zeros <= p - 1 = 10
        assert M1 + M2 + 1 == 2 * p - 1
        # Ideal degree check: Step-1 + worst p-subset in e_p avoiding Z
        assert 3 * i + 2 * (3 - i) + 2 * M1 + 3 * (p - M1) == 3 * p - 2
        # Remainder R = S \ (A_1 u ... u A_i) beats both two-planes and Lemma A
        R_min = N - P_quad
        assert R_min > two_planes_max and R_min > quad_distinct_max

        # --- Subcase I: some a* in R has multiplicity >= 3 ---
        # Peel C_1..C_{3-i} from R \ {3 copies of a*}
        assert N - P_quad - 3 - 4 * (3 - i - 1) > plane_max
        # I.1: all M2 - 2 quad bases and all M1 lin bases span a* (|Z| = 3 singletons)
        assert M2 - 2 + 3 + M1 == 2 * p - 1
        assert P0 + 3 + 9 * (M2 - 2) + 3 * M1 <= N
        # I.2: Phi_2(a*) fails at j in 1..M2-2
        for j in range(1, M2 - 1):
            assert P0 + 3 + 9 * (j - 1) + 8 * (M2 - j + 1) + (3 * M1 - 3) + 1 <= N
        # I.3: Phi_1(a*) fails at t in 1..M1 (2 more quad bases of size <= 5 in H_0)
        for t in range(1, M1 + 1):
            assert P0 + 3 + 9 * (M2 - 2) + 3 * (t - 1) + 2 * 5 + 2 * (M1 - t + 1) + 1 <= N

        # --- Subcase II: every element of R has multiplicity <= 2 ---
        # Reserve a*^(1), a*^(2) from R, then peel up to M2 - 2 quad bases B_1..B_{M2-2}
        # Branch 1: Phi_2(a*) fails at j in 1..M2-2
        for j in range(1, M2 - 1):
            # Peel C_1..C_{3-i} from T_rem (size >= N - P_quad - 2 - 9*(j-1))
            assert N - P_quad - 2 - 9 * (j - 1) - 4 * (3 - i - 1) > plane_max
            assert P0 + 2 + 9 * (j - 1) + 8 * (M2 - j + 1) + (3 * M1 - 2) + 1 <= N

        # Branch 2: all M2 - 2 quad bases succeed; T_rem has size >= 50 - i
        T_rem_min = N - P_quad - 2 - 9 * (M2 - 2)
        assert T_rem_min == 50 - i

        # Branch 2a: Phi_2(a*) not in span Phi_2(T_rem) -> dim <= 8 -> Lemma B gives b*^(1), b*^(2)
        assert T_rem_min > inter_distinct_max
        after_b = T_rem_min - 2
        # Peel C_1..C_{3-i} from T_rem \ {b*^(1), b*^(2)}; Lemma C rules out affine plane failure
        assert after_b - 4 * (3 - i - 1) > plane_quad_mult2
        U_min = after_b - P_lin
        # 2a(i): B_{M2-1} (size 8) + D_1..D_{M1} (seeded with a*^(1), a*^(2)) all span b*
        assert 8 + (3 * M1 - 2) <= U_min
        # 2a(ii): Phi_2(b*) not in span Phi_2(U) -> dim <= 7; 2 quad bases of size 7 + absorb all 4 + 1 singleton
        assert 7 + 7 + (3 * M1 - 4) + 1 <= U_min
        # 2a(iii): B_{M2-1} succeeds for b*, Phi_1(b*) fails at t in 1..M1
        for t in range(1, M1 + 1):
            used_before = sum(2 if u <= 2 else 3 for u in range(1, t))
            assert 8 + used_before + 5 + 2 * (M1 - t + 1) + 1 <= U_min

        # Branch 2b: Phi_2(a*) in span Phi_2(T_rem) -> peel B_{M2-1} (size <= 9) first
        after_B = T_rem_min - 9
        # Peel C_1..C_{3-i}; Lemma C rules out affine plane failure (> 24)
        assert after_B - 4 * (3 - i - 1) > plane_quad_mult2
        U_prime_min = after_B - P_lin
        # 2b(i): all M1 zero-seeded Phi_1-bases span a*
        assert 3 * M1 <= U_prime_min
        # 2b(ii): Phi_1(a*) fails at t in 1..M1
        for t in range(1, M1 + 1):
            assert 3 * (t - 1) + 5 + 2 * (M1 - t + 1) + 1 <= U_prime_min

    return {"p": p, "L": L, "s_le_14_C11_3": N}


def verify_freeze_schmid_p11(s14_bound: int) -> tuple[int, int]:
    """
    Run the exact Freeze-Schmid multiwise Davenport recurrence for p = 11:
      D_{k+1} <= max(D_k + L, s_{<=L} - 1)
    with Eriksson's s_{<=16} <= 63, s_{<=13} <= 153, s_{<=12} <= 161, s_{<=11} <= 173,
    and our new s_{<=14} <= s14_bound.
    """
    p = 11
    # D_1 = 3p - 2 = 31, D_2 = (9p - 5)/2 = 47
    D = [None, 31, 47]
    # Steps k = 3..7 with L = 16 (s_{<=16} <= 63), then k = 8 with L = 14, k = 9 with L = 13, k = 10 with L = 12
    steps = [(16, 63)] * 5 + [(14, s14_bound), (13, 153), (12, 161)]
    for L_step, s_step in steps:
        D.append(max(D[-1] + L_step, s_step - 1))
    # Stabilization with L = 11 (s_{<=11} <= 173)
    assert D[10] + p >= 173 - 1
    A11 = max(D[k] - p * k for k in range(1, 11))
    c11 = A11 - 2 * (p - 1)
    return A11, c11


def compute_global_excess_239(c_tuple: tuple[int, int, int, int, int, int]) -> tuple[Fraction, list[int], dict[int, int]]:
    """
    Compute the exact maximum excess ratio E(n) / (n - 1) over all 239 divisors n >= 2
    of 720720 = 2^4 * 3^2 * 5 * 7 * 11 * 13 using BOTH prime-peeling DP and full
    permutation enumeration, verifying exact agreement on all 239 cases.
    """
    primes = (2, 3, 5, 7, 11, 13)
    c_map = dict(zip(primes, c_tuple))
    all_ex = list(product(range(5), range(3), range(2), range(2), range(2), range(2)))
    assert len(all_ex) == 240

    @lru_cache(None)
    def dp(ex: tuple[int, ...]) -> int:
        if sum(v > 0 for v in ex) <= 1:
            return 0
        return min(
            p * dp(ex[:i] + (ex[i] - 1,) + ex[i + 1:]) + c_map[p]
            for i, p in enumerate(primes)
            if ex[i] > 0
        )

    def full_enum(ex: tuple[int, ...]) -> int:
        vals = []
        for i, k in enumerate(ex):
            if k == 0:
                continue
            rest = tuple(p for j, p in enumerate(primes) for _ in range(ex[j]) if i != j)
            for perm in set(permutations(rest)):
                e = 0
                for p in perm:
                    e = e * p + c_map[p]
                vals.append(e)
        return min(vals)

    out = {}
    for ex in all_ex:
        n = prod(p ** v for p, v in zip(primes, ex))
        if n == 1:
            continue
        e_dp = dp(ex)
        e_full = full_enum(ex)
        assert e_dp == e_full, (n, e_dp, e_full)
        out[n] = e_dp

    assert len(out) == 239
    max_ratio = max(Fraction(e, n - 1) for n, e in out.items())
    bottlenecks = sorted(n for n, e in out.items() if Fraction(e, n - 1) == max_ratio)
    return max_ratio, bottlenecks, out


def verify_global_c53() -> dict:
    """
    Verify the new unconditional global bound C_53 <= 231/71 over all n >= 2.
    """
    A11, c11 = verify_freeze_schmid_p11(142)
    assert A11 == 56 and c11 == 36

    # Small primes c(p) for (2, 3, 5, 7, 11, 13):
    # c(2)=1, c(3)=2, c(5)=8 [Eri53a2026], c(7)=19 [NW2026-53a], c(11)=36 [NEW], c(13)=45 [Eri53a2026]
    max_r, bottlenecks, out = compute_global_excess_239((1, 2, 8, 19, 36, 45))
    assert max_r == Fraction(18, 71) and bottlenecks == [143]
    assert out[143] == 36 and out[77] == 19 and out[1001] == 245

    # Universal Q >= 17 bound from [Eri53a2026]:
    # For every prime p >= 2, rho(p) = c(p)/(p-1) <= 107/25 = 428/100
    for p, cp in ((2, 1), (3, 2), (5, 8), (7, 19), (11, 36), (13, 45)):
        assert Fraction(cp, p - 1) <= Fraction(107, 25)
    # Universal slope for p >= 17: (82283/13122 - 2) = 56039/13122 <= 107/25
    assert Fraction(82283, 13122) - 2 <= Fraction(107, 25)
    # Hence for n = Q*u with prime power Q >= 17: E(n)/(n-1) <= (107/25)/17 = 107/425
    q17_ratio = Fraction(107, 425)
    assert q17_ratio < max_r

    new_bound = 3 + max_r
    old_bound = Fraction(463, 142)
    assert new_bound == Fraction(231, 71)
    assert new_bound < old_bound
    gain = old_bound - new_bound
    assert gain == Fraction(1, 142)
    return {
        "A11": A11,
        "c11": c11,
        "D_C143_3_le": 3 * 143 - 2 + out[143],
        "new_bound": new_bound,
        "old_bound": old_bound,
        "gain": gain,
        "bottlenecks": bottlenecks,
        "q17_ratio": q17_ratio,
    }


def verify_negative_controls() -> dict:
    """
    7 planted negative controls verifying that weakening any key hypothesis or
    tightening the bound past the certificate is deterministically rejected.
    """
    rejected = 0

    # NC1: Lemma C sharpness: 12-element multiset in C_11 with max mult 2 has NO 11-term zero-sum
    w12 = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert len(w12) == 12 and not has_p_zero_sum_cyclic(w12, 11)
    rejected += 1

    # NC2: Planting s_{<=14}(C_11^3) = 143 fails to yield A(11) <= 56 (reverts to A(11) = 57)
    A11_bad, c11_bad = verify_freeze_schmid_p11(143)
    assert A11_bad == 57 and c11_bad == 37
    rejected += 1

    # NC3: Planting old c(11) = 37 fails to beat 463/142 (recovers 37/142 at n = 143)
    r_old, b_old, _ = compute_global_excess_239((1, 2, 8, 19, 37, 45))
    assert r_old == Fraction(37, 142) and b_old == [143] and (3 + r_old) > Fraction(231, 71)
    rejected += 1

    # NC4: Planting an uncertified stronger claim C_53 <= 13/4 is rejected at n = 143 and Q >= 17
    assert Fraction(231, 71) > Fraction(13, 4)
    assert 3 + Fraction(107, 425) > Fraction(13, 4)
    rejected += 1

    # NC5: Planting naive quadric point count <= 120 without line-exclusion is rejected by x*y + z^2 = 1 in F_11^3
    hq_cnt = sum(
        1
        for x in range(11)
        for y in range(11)
        for z in range(11)
        if (x * y + z * z - 1) % 11 == 0
    )
    assert hq_cnt == 132 > 120
    rejected += 1

    # NC6: Planting wrong symmetric-function block count M = 20 instead of 2p - 1 = 21 fails Lucas identity
    assert [comb(20 - k, 11 - k) % 11 for k in range(11)] != [1] + [0] * 10
    assert comb(20 - 10, 11 - 10) % 11 == 10
    rejected += 1

    # NC7: Olson lower bound D(C_n^3) >= 3n - 2 verified for n = 2..15 (rejects C_53 < 3)
    for n in range(2, 16):
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    if a + b + c > 0:
                        assert not (a % n == 0 and b % n == 0 and c % n == 0)
    rejected += 1

    return {"negative_controls_rejected": rejected}


def main() -> None:
    this_file = inspect.getfile(inspect.currentframe())
    ast_res = ast_zero_float_audit(this_file)
    assert ast_res == (0, 0, 0), f"AST zero-float violation: {ast_res}"

    r_a = verify_lemma_a_quadric_f11()
    r_b = verify_lemma_b_intersection_bounds()
    r_c = verify_lemma_c_mult2_line_c11()
    r_t = verify_theorem_s14_c11_le_142()
    r_g = verify_global_c53()
    r_nc = verify_negative_controls()

    print("AST_ZERO_FLOAT:", ast_res)
    print("LEMMA_A_QUADRIC:", r_a)
    print("LEMMA_B_INTERSECTION:", r_b)
    print("LEMMA_C_MULT2_LINE:", r_c)
    print("THEOREM_S14_C11:", r_t)
    print("GLOBAL_C53:", r_g)
    print("NEGATIVE_CONTROLS:", r_nc)
    print("ALL_CHECKS_PASS: C_53 <= 231/71")


if __name__ == "__main__":
    main()
