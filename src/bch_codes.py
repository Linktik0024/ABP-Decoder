"""Exact finite-field primitive narrow-sense binary BCH & extended BCH code builder."""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _gf_build(m: int, prim_poly: int):
    """Build exp/log tables for GF(2^m) with primitive polynomial prim_poly."""
    q = 1 << m
    mask = q - 1
    exp_tbl = [0] * (2 * mask)
    log_tbl = [-1] * q
    x = 1
    for i in range(mask):
        exp_tbl[i] = x
        exp_tbl[i + mask] = x
        log_tbl[x] = i
        x <<= 1
        if x & q:
            x ^= prim_poly
    assert len(set(exp_tbl[:mask])) == mask, "Polynomial is not primitive"
    return exp_tbl, log_tbl, mask


def _poly_mul_gf2(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] ^= 1
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_divmod_gf2(a: list[int], b: list[int]) -> Tuple[list[int], list[int]]:
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    db = len(b) - 1
    if len(a) - 1 < db:
        return [0], a
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if a[i]:
            q[i - db] = 1
            for j in range(db + 1):
                a[i - db + j] ^= b[j]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    return q, a


def _minimal_poly_gf2(m: int, prim_poly: int, power: int) -> list[int]:
    """Compute minimal polynomial of alpha^power over GF(2), ascending degree order."""
    exp_tbl, log_tbl, mask = _gf_build(m, prim_poly)
    coset = []
    cur = power % mask
    while cur not in coset:
        coset.append(cur)
        cur = (2 * cur) % mask
    # Multiply (x - alpha^c) in GF(2^m)[x]
    poly = [1]  # coefficients in GF(2^m), ascending degree
    for c in coset:
        root = exp_tbl[c]
        nxt = [0] * (len(poly) + 1)
        for i, coeff in enumerate(poly):
            if coeff:
                # coeff * x
                nxt[i + 1] ^= coeff
                # coeff * root
                prod = exp_tbl[log_tbl[coeff] + log_tbl[root]]
                nxt[i] ^= prod
        poly = nxt
    assert all(v in (0, 1) for v in poly), f"Minimal poly not over GF(2): {poly}"
    return poly


def gf2_rref(mat: np.ndarray) -> Tuple[np.ndarray, list[int]]:
    """Row-reduced echelon form over GF(2)."""
    A = (mat.copy().astype(np.uint8) & 1)
    m, n = A.shape
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        ones = np.flatnonzero(A[row:, col])
        if ones.size == 0:
            continue
        piv = row + int(ones[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        others = np.flatnonzero(A[:, col])
        for r in others:
            if r != row:
                A[r] ^= A[row]
        pivots.append(col)
        row += 1
    return A[:row], pivots


def generator_from_H(H: np.ndarray) -> np.ndarray:
    """Compute full-rank generator matrix G (k, n) satisfying G @ H.T == 0 (mod 2)."""
    H_rref, piv_cols = gf2_rref(H)
    m, n = H_rref.shape
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    k = len(free_cols)
    G = np.zeros((k, n), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        G[idx, fc] = 1
        for r, pc in enumerate(piv_cols):
            G[idx, pc] = H_rref[r, fc]
    assert np.all((G.astype(np.int32) @ H.astype(np.int32).T) % 2 == 0)
    return G


def build_primitive_bch(m: int, prim_poly: int, t: int, extended: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build narrow-sense primitive BCH(2^m - 1, k) or extended eBCH(2^m, k).

    Returns:
        G: (k, n) uint8 generator matrix
        H_cyc: (n-k, n) uint8 cyclic (or extended cyclic) parity-check matrix
        H_sys: (n-k, n) uint8 systematic parity-check matrix [I | P] (modulo col pivots)
        g_poly: generator polynomial coefficients (ascending degree)
    """
    n_prim = (1 << m) - 1
    seen = set()
    g_poly = [1]
    for j in range(1, 2 * t + 1):
        # Canonical coset representative
        cur = j % n_prim
        coset = set()
        while cur not in coset:
            coset.add(cur)
            cur = (2 * cur) % n_prim
        rep = min(coset)
        if rep not in seen:
            seen.add(rep)
            mp = _minimal_poly_gf2(m, prim_poly, rep)
            g_poly = _poly_mul_gf2(g_poly, mp)

    r = len(g_poly) - 1
    k = n_prim - r

    # x^n_prim + 1
    xn_plus_1 = [0] * (n_prim + 1)
    xn_plus_1[0] = 1
    xn_plus_1[n_prim] = 1
    h_poly, rem = _poly_divmod_gf2(xn_plus_1, g_poly)
    assert rem == [0], "g(x) does not divide x^n + 1"
    assert len(h_poly) - 1 == k

    # Reciprocal check polynomial h*(x) = x^k h(x^-1) gives cyclic H of shape (r, n_prim)
    h_rec = list(reversed(h_poly))
    H_prim = np.zeros((r, n_prim), dtype=np.uint8)
    for row in range(r):
        H_prim[row, row : row + k + 1] = h_rec

    # Cyclic generator matrix G_prim (k, n_prim) from shifts of g(x)
    G_prim = np.zeros((k, n_prim), dtype=np.uint8)
    for row in range(k):
        G_prim[row, row : row + r + 1] = g_poly
    assert np.all((G_prim.astype(np.int32) @ H_prim.astype(np.int32).T) % 2 == 0)

    if extended:
        n = n_prim + 1
        # Append overall even parity bit
        parity_col = (G_prim.sum(axis=1, keepdims=True) % 2).astype(np.uint8)
        G = np.concatenate([G_prim, parity_col], axis=1)

        H_cyc = np.zeros((r + 1, n), dtype=np.uint8)
        H_cyc[:r, :n_prim] = H_prim
        H_cyc[r, :] = 1
        # Note: H_cyc has one dense row of weight n; compute systematic RREF H_sys too
        H_sys, pivs = gf2_rref(H_cyc)
        assert H_sys.shape == (n - k, n), f"Rank mismatch: {H_sys.shape}"
        # Also make a cleaner cyclic-like H by reducing the all-ones row only in H_sys;
        # keep H_cyc exact standard extended cyclic form.
        assert np.all((G.astype(np.int32) @ H_cyc.astype(np.int32).T) % 2 == 0)
        assert np.all((G.astype(np.int32) @ H_sys.astype(np.int32).T) % 2 == 0)
    else:
        n = n_prim
        G = G_prim
        H_cyc = H_prim
        H_sys, pivs = gf2_rref(H_cyc)
        assert H_sys.shape == (n - k, n)
        assert np.all((G.astype(np.int32) @ H_sys.astype(np.int32).T) % 2 == 0)

    return G, H_cyc, H_sys, g_poly


@dataclass
class LinearCode:
    name: str
    n: int
    k: int
    d_min: int
    G: np.ndarray        # (k, n) uint8
    H_cyc: np.ndarray    # (n-k, n) uint8
    H_sys: np.ndarray    # (n-k, n) uint8

    @property
    def m(self) -> int:
        return self.n - self.k

    @property
    def rate(self) -> float:
        return self.k / self.n


def build_pac_128_64() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arikan (2019) PAC(128, 64) with Reed-Muller RM(3,7) rate profile & conv precoder 0o133."""
    n = 128
    # Polar kernel F^{\otimes 7}
    F = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    Fn = F.copy()
    for _ in range(6):
        Fn = np.kron(Fn, F).astype(np.uint8)
    # RM(3, 7) information set: indices with popcount(i) >= 4 -> exactly 64 rows, d_min = 16
    info_idx = [i for i in range(n) if bin(i).count("1") >= 4]
    assert len(info_idx) == 64

    # Rate-1 convolutional precoder g = [1, 0, 1, 1, 0, 1, 1] (octal 133)
    g = [1, 0, 1, 1, 0, 1, 1]
    T = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for d, gv in enumerate(g):
            if gv and i + d < n:
                T[i, i + d] = 1
    G_full = (T.astype(np.int32) @ Fn.astype(np.int32)) % 2
    G = G_full[info_idx].astype(np.uint8)
    # Parity-check matrix = dual space of G
    H_sys = generator_from_H(G)
    H_sys, _ = gf2_rref(H_sys)
    assert H_sys.shape == (64, 128)
    assert np.all((G.astype(np.int32) @ H_sys.astype(np.int32).T) % 2 == 0)
    return G, H_sys.copy(), H_sys


def get_code(name: str) -> LinearCode:
    key = name.lower().replace("_", "").replace("-", "")
    if key in ("ebch12864", "ebch(128,64)"):
        # GF(2^7): x^7 + x^3 + 1 = 0b10001001 = 0x89, t=10 -> BCH(127,64,21) -> eBCH(128,64,22)
        G, H_cyc, H_sys, _ = build_primitive_bch(m=7, prim_poly=0x89, t=10, extended=True)
        assert G.shape == (64, 128) and H_sys.shape == (64, 128)
        return LinearCode("eBCH(128,64)", 128, 64, 22, G, H_cyc, H_sys)
    elif key in ("pac12864", "pac(128,64)"):
        G, H_cyc, H_sys = build_pac_128_64()
        return LinearCode("PAC(128,64)", 128, 64, 16, G, H_cyc, H_sys)
    elif key in ("bch12764", "bch(127,64)"):
        G, H_cyc, H_sys, _ = build_primitive_bch(m=7, prim_poly=0x89, t=10, extended=False)
        assert G.shape == (64, 127) and H_sys.shape == (63, 127)
        return LinearCode("BCH(127,64)", 127, 64, 21, G, H_cyc, H_sys)
    elif key in ("bch255131", "bch(255,131)"):
        # GF(2^8): x^8 + x^4 + x^3 + x^2 + 1 = 0b100011101 = 0x11D, t=18 -> BCH(255,131,37)
        G, H_cyc, H_sys, _ = build_primitive_bch(m=8, prim_poly=0x11D, t=18, extended=False)
        assert G.shape == (131, 255) and H_sys.shape == (124, 255)
        return LinearCode("BCH(255,131)", 255, 131, 37, G, H_cyc, H_sys)
    elif key in ("bch6336", "bch(63,36)"):
        # GF(2^6): x^6 + x + 1 = 0b1000011 = 0x43, t=5 -> BCH(63,36,11)
        G, H_cyc, H_sys, _ = build_primitive_bch(m=6, prim_poly=0x43, t=5, extended=False)
        assert G.shape == (36, 63) and H_sys.shape == (27, 63)
        return LinearCode("BCH(63,36)", 63, 36, 11, G, H_cyc, H_sys)
    else:
        raise ValueError(f"Unknown code: {name}")


def save_code_artifacts(code: LinearCode, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    safe = code.name.replace("(", "_").replace(",", "_").replace(")", "")
    np.savez(
        os.path.join(out_dir, f"{safe}.npz"),
        n=code.n,
        k=code.k,
        d_min=code.d_min,
        G=code.G,
        H_cyc=code.H_cyc,
        H_sys=code.H_sys,
    )


if __name__ == "__main__":
    # Cross-check BCH(63,36) against CrossMPT's Codes_DB/BCH_N63_K36.txt
    root = Path(__file__).resolve().parents[1]
    ref_path = root / "third_party/crossmpt/Codes_DB/BCH_N63_K36.txt"
    c63 = get_code("BCH(63,36)")
    if os.path.exists(ref_path):
        H_ref = np.loadtxt(ref_path, dtype=np.uint8)
        # Verify identical row space or identical polynomial weight
        H_r1, _ = gf2_rref(H_ref)
        H_r2, _ = gf2_rref(c63.H_cyc)
        same_exact = np.array_equal(H_r1, H_r2)
        print(f"BCH(63,36) vs CrossMPT Codes_DB: shape={H_ref.shape}, "
              f"row0_wt_ref={int(H_ref[0].sum())}, row0_wt_ours={int(c63.H_cyc[0].sum())}, "
              f"same_rref={same_exact}")

    for cname in ["eBCH(128,64)", "BCH(255,131)"]:
        c = get_code(cname)
        save_code_artifacts(c, str(root / "data"))
        # Quick randomized check of G*H^T == 0 and minimum observed weight of G rows
        rng = np.random.default_rng(42)
        msgs = rng.integers(0, 2, size=(1000, c.k), dtype=np.uint8)
        cws = (msgs.astype(np.int32) @ c.G.astype(np.int32)) % 2
        syn_cyc = (cws @ c.H_cyc.astype(np.int32).T) % 2
        syn_sys = (cws @ c.H_sys.astype(np.int32).T) % 2
        assert syn_cyc.sum() == 0 and syn_sys.sum() == 0
        row_wts_cyc = c.H_cyc.sum(axis=1)
        row_wts_sys = c.H_sys.sum(axis=1)
        min_g_wt = int(c.G.sum(axis=1).min())
        print(
            f"{c.name}: n={c.n}, k={c.k}, m={c.m}, d_min={c.d_min}, min_wt(G_rows)={min_g_wt}, "
            f"H_cyc row_wt=[{int(row_wts_cyc.min())},{int(row_wts_cyc.max())}] (mean={row_wts_cyc.mean():.1f}), "
            f"H_sys row_wt=[{int(row_wts_sys.min())},{int(row_wts_sys.max())}] (mean={row_wts_sys.mean():.1f})"
        )
