"""5G NR LDPC BG1 (3GPP TS 38.212, i_LS=0) Graph Builder & CN-Degree Curriculum Generator.

Supports:
  - Arbitrary lifting Z in {2, 4, 6, 8, 16, 32, 64, 128}
  - Exact 5G NR puncturing (first 2*Z systematic bits)
  - Exact CN-degree curriculum from low-rate BG1:
      1. Drop high-degree CN rows first (d_c <= 6 -> <= 8 -> <= 10)
      2. Smoothly bridge the [10, 19] degree gap via valid 3GPP column shortening of BG1's 4 core rows
         (creating exact core CN degrees 12, 14, 16, 18 before restoring full degree-19 BG1!)
      3. Multi-rate BG1 evaluation (R = 1/3, 1/2, 2/3, 3/4, 5/6)
  - Fast vectorized PyTorch GPU Flooding Min-Sum (MS10) and Layered Normalized Min-Sum (NMS6) baselines
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


_BG1_CACHE: Optional[np.ndarray] = None


def load_5g_bg1_ils0() -> np.ndarray:
    global _BG1_CACHE
    if _BG1_CACHE is None:
        import os
        npy_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "nr_bg1_ils0.npy",
        )
        if os.path.exists(npy_path):
            bm = np.load(npy_path).astype(np.int64)
        else:
            from sionna.phy.fec.ldpc import LDPC5GEncoder
            enc = LDPC5GEncoder(k=640, n=1280)
            bm = np.asarray(enc._load_basegraph(0, "bg1"), dtype=np.int64)
            os.makedirs(os.path.dirname(npy_path), exist_ok=True)
            np.save(npy_path, bm)
        assert bm.shape == (46, 68)
        _BG1_CACHE = bm
    return _BG1_CACHE.copy()


@dataclass
class SparseLDPCGraph:
    name: str
    z: int
    n: int                    # active variable nodes (after optional shortening)
    m: int                    # active check nodes
    k: int                    # information bits (after optional shortening)
    n_punc: int               # punctured systematic bits (2*Z)
    n_tx: int                 # transmitted bits = n - n_punc
    rate: float               # effective rate k / n_tx
    v_idx: torch.Tensor       # [E] long
    c_idx: torch.Tensor       # [E] long
    is_punc: torch.Tensor     # [n] float (1 on 0..n_punc-1, 0 otherwise)
    info_mask: torch.Tensor   # [n] bool (true on information bits 0..k-1)
    cn_deg_hist: Dict[int, int]
    # Base-graph row-grouping for fast Layered NMS6 (each base row has Z parallel independent checks!)
    row_blocks: List[Tuple[torch.Tensor, torch.Tensor]]  # list of (v_idx_r, c_idx_r) per base row


def build_bg1_submatrix(
    z: int,
    m_b_rows: int = 46,
    max_cn_deg: Optional[int] = None,
    shorten_info_cols: int = 0,
    device: torch.device = torch.device("cpu"),
    name: str = "",
) -> SparseLDPCGraph:
    """Build exact 5G NR BG1 lifted sparse Tanner graph with optional CN-degree pruning & 3GPP shortening.

    - m_b_rows: number of base rows to keep (46 = R~1/3, 24 = R~1/2, 13 = R~2/3, 9 = R~3/4, 6 = R~5/6)
      Corresponding active base columns = 22 + m_b_rows (standard 5G NR parity truncation).
    - shorten_info_cols: number of systematic info columns (from the end of 0..21, never puncturing cols 0..1!)
      set to known-0 (deleted from H). Removing s info cols cleanly lowers the 4 degree-19 core rows
      through degrees 18, 17, 16, 15, 14, 13, 12, 11, 10!
    - max_cn_deg: if set, drop base CN rows whose effective degree exceeds max_cn_deg.
    """
    bm_full = load_5g_bg1_ils0()
    n_b_cols = 22 + m_b_rows
    bm = bm_full[:m_b_rows, :n_b_cols].copy()

    # Keep columns: [0 .. 22 - shorten - 1] union [22 .. n_b_cols - 1]
    assert 0 <= shorten_info_cols <= 14, "Must keep at least 8 info cols (incl. 2 punctured cols)"
    k_b = 22 - shorten_info_cols
    keep_cols = list(range(k_b)) + list(range(22, n_b_cols))
    bm = bm[:, keep_cols]

    # Filter CN rows by effective degree if max_cn_deg is set
    row_degs = (bm >= 0).sum(axis=1)
    if max_cn_deg is not None:
        keep_rows = [r for r in range(bm.shape[0]) if row_degs[r] <= max_cn_deg and row_degs[r] > 0]
        bm = bm[keep_rows, :]
        row_degs = (bm >= 0).sum(axis=1)

    m_b_act, n_b_act = bm.shape
    uniq, cnts = np.unique(row_degs, return_counts=True)
    deg_hist = {int(u): int(c) for u, c in zip(uniq, cnts)}

    # Lift base matrix by Z: P_{i,j} = V_{i,j} mod Z
    v_list = []
    c_list = []
    row_blocks = []
    base_arange = np.arange(z, dtype=np.int64)
    for r in range(m_b_act):
        rv_list = []
        rc_list = []
        c_off = r * z
        for c in range(n_b_act):
            sh = int(bm[r, c])
            if sh >= 0:
                p = sh % z
                v_nodes = c * z + ((base_arange + p) % z)
                c_nodes = c_off + base_arange
                rv_list.append(v_nodes)
                rc_list.append(c_nodes)
        if rv_list:
            rv = np.concatenate(rv_list)
            rc = np.concatenate(rc_list)
            v_list.append(rv)
            c_list.append(rc)
            row_blocks.append((
                torch.from_numpy(rv).to(device=device, dtype=torch.long),
                torch.from_numpy(rc).to(device=device, dtype=torch.long),
            ))

    v_idx = torch.from_numpy(np.concatenate(v_list)).to(device=device, dtype=torch.long) if v_list else torch.empty(0, dtype=torch.long, device=device)
    c_idx = torch.from_numpy(np.concatenate(c_list)).to(device=device, dtype=torch.long) if c_list else torch.empty(0, dtype=torch.long, device=device)

    n = n_b_act * z
    m = m_b_act * z
    k = k_b * z
    n_punc = 2 * z
    n_tx = n - n_punc
    # For rate calculations on CN-pruned subgraphs, keep full low-rate denominator (k / (n_full_tx))
    # or effective k / n_tx (note: when m_b_rows=46 & shorten=0, n_tx = 66*z, k = 22*z -> rate = 1/3 exact!)
    rate = k / n_tx

    is_punc = torch.zeros((n,), device=device, dtype=torch.float32)
    is_punc[:n_punc] = 1.0
    info_mask = torch.zeros((n,), device=device, dtype=torch.bool)
    info_mask[:k] = True

    lbl = name or f"BG1_Z{z}_mb{m_b_rows}_sh{shorten_info_cols}_dmax{max_cn_deg}"
    return SparseLDPCGraph(
        name=lbl, z=z, n=n, m=m, k=k, n_punc=n_punc, n_tx=n_tx, rate=rate,
        v_idx=v_idx, c_idx=c_idx, is_punc=is_punc, info_mask=info_mask,
        cn_deg_hist=deg_hist, row_blocks=row_blocks,
    )


def get_fine_cn_degree_stages() -> List[Dict]:
    """User's CN-degree curriculum stages on low-rate BG1 (m_b=46):
      Stage 1: drop CNs > 6  (degrees {3,4,5,6})
      Stage 2: drop CNs > 8  (degrees {3..8})
      Stage 3: drop CNs > 10 (degrees {3..10}, all 42 non-core rows)
      Stage 4-7: fine [10, 19] bridge via 3GPP shortening of BG1 core rows:
        - shorten=9 -> core CN deg ~11-12
        - shorten=7 -> core CN deg ~13-14
        - shorten=4 -> core CN deg ~15-16
        - shorten=2 -> core CN deg ~17-18
      Stage 8: Full BG1 (shorten=0 -> core CN deg = 19, plus multi-rate exposure)
    """
    return [
        {"stage": 1, "label": "d<=6",        "m_b_rows": 46, "max_cn_deg": 6,    "shorten": 0, "snr_range": (0.0, 2.5)},
        {"stage": 2, "label": "d<=8",        "m_b_rows": 46, "max_cn_deg": 8,    "shorten": 0, "snr_range": (0.0, 2.5)},
        {"stage": 3, "label": "d<=10",       "m_b_rows": 46, "max_cn_deg": 10,   "shorten": 0, "snr_range": (0.0, 2.5)},
        {"stage": 4, "label": "d_bridge_12", "m_b_rows": 46, "max_cn_deg": None, "shorten": 9, "snr_range": (0.0, 2.5)},
        {"stage": 5, "label": "d_bridge_14", "m_b_rows": 46, "max_cn_deg": None, "shorten": 7, "snr_range": (0.0, 2.5)},
        {"stage": 6, "label": "d_bridge_16", "m_b_rows": 46, "max_cn_deg": None, "shorten": 4, "snr_range": (0.0, 3.0)},
        {"stage": 7, "label": "d_bridge_18", "m_b_rows": 46, "max_cn_deg": None, "shorten": 2, "snr_range": (0.5, 3.5)},
        {"stage": 8, "label": "d=19_full",   "m_b_rows": 46, "max_cn_deg": None, "shorten": 0, "snr_range": (0.5, 4.0)},
    ]


@torch.no_grad()
def sample_ldpc_awgn_zero_cw(
    graph: SparseLDPCGraph,
    B: int,
    ebno_db: torch.Tensor,  # [B, 1] or scalar float
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample punctured BPSK-AWGN channel for all-zero codeword with EXACT codeword invariance.

    Punctured bits get |y| = 0 and UNIFORM RANDOM sign in {+1, -1} so all-zero codeword
    is strictly equivalent to random codewords under sign-equivariant decoders!
    Returns (y_ch [B, N], mag [B, N], sgn_y [B, N], syn_pm1 [B, M]).
    """
    if not torch.is_tensor(ebno_db):
        ebno_t = torch.full((B, 1), float(ebno_db), device=device, dtype=torch.float32)
    else:
        ebno_t = ebno_db.to(device=device, dtype=torch.float32).view(B, 1)

    snr_lin = (10.0 ** (ebno_t / 10.0)) * (2.0 * graph.rate)
    sigma = torch.rsqrt(snr_lin)
    y = 1.0 + torch.randn((B, graph.n), device=device, dtype=torch.float32) * sigma

    # Zero out punctured bits & assign random +/-1 erasure signs (strictly codeword-invariant!)
    punc_mask = graph.is_punc.bool().unsqueeze(0)  # [1, N]
    rand_sgn = torch.where(torch.rand((B, graph.n), device=device) < 0.5, -1.0, 1.0)
    y = torch.where(punc_mask, torch.zeros_like(y), y)
    mag = y.abs()
    sgn_y = torch.where(punc_mask, rand_sgn, torch.where(y < 0, -torch.ones_like(y), torch.ones_like(y)))
    hb = (sgn_y < 0).to(torch.int32)

    # Sparse syndrome mod 2: count hb along edges into c_idx
    syn_cnt = torch.zeros((B, graph.m), device=device, dtype=torch.int32)
    if graph.v_idx.numel() > 0:
        syn_cnt.index_add_(1, graph.c_idx, hb.index_select(1, graph.v_idx))
    syn_bin = (syn_cnt & 1).float()
    syn_pm1 = 1.0 - 2.0 * syn_bin
    return y, mag, sgn_y, syn_pm1


@torch.no_grad()
def decode_flooding_ms(
    graph: SparseLDPCGraph,
    L_ch: torch.Tensor,   # [B, N] channel LLR (0 on punctured bits)
    iters: int = 10,
    scale: float = 1.0,   # 1.0 = standard MS10, 0.75 = NMS
) -> torch.Tensor:
    """Fast GPU vectorized Flooding Min-Sum (MS10 / NMS) on SparseLDPCGraph. Returns hard bits [B, N]."""
    B, N = L_ch.shape
    M = graph.m
    E = graph.v_idx.numel()
    dev = L_ch.device
    v_idx, c_idx = graph.v_idx, graph.c_idx

    c2v = torch.zeros((B, E), device=dev, dtype=torch.float32)
    idx_c_exp = c_idx.unsqueeze(0).expand(B, E)

    for _ in range(iters):
        # V -> C: v2c = L_ch[v] + sum_{c' != c} c2v
        tot_v = L_ch.clone()
        tot_v.index_add_(1, v_idx, c2v)
        v2c = tot_v.index_select(1, v_idx) - c2v

        # C -> V: exact min1 / min2 + sign product per check node
        sgn_e = torch.where(v2c < 0, -torch.ones_like(v2c), torch.ones_like(v2c))
        abs_e = v2c.abs()

        # Total sign per check via count of negatives mod 2
        neg_cnt = torch.zeros((B, M), device=dev, dtype=torch.int32)
        neg_cnt.index_add_(1, c_idx, (v2c < 0).to(torch.int32))
        tot_sgn_c = torch.where((neg_cnt & 1) == 1, -1.0, 1.0)
        out_sgn = tot_sgn_c.index_select(1, c_idx) * sgn_e

        # min1 per check
        min1 = torch.full((B, M), 1e9, device=dev, dtype=torch.float32)
        min1.scatter_reduce_(1, idx_c_exp, abs_e, reduce="amin", include_self=False)
        min1_e = min1.index_select(1, c_idx)

        # Count how many edges hit min1 (handles ties cleanly!)
        is_min1 = (abs_e <= min1_e + 1e-7)
        min1_cnt = torch.zeros((B, M), device=dev, dtype=torch.int32)
        min1_cnt.index_add_(1, c_idx, is_min1.to(torch.int32))
        # min2: mask out min1 edges
        abs_no_min1 = torch.where(is_min1, torch.full_like(abs_e, 1e9), abs_e)
        min2 = torch.full((B, M), 1e9, device=dev, dtype=torch.float32)
        min2.scatter_reduce_(1, idx_c_exp, abs_no_min1, reduce="amin", include_self=False)
        min2_e = min2.index_select(1, c_idx)

        use_min2 = is_min1 & (min1_cnt.index_select(1, c_idx) == 1)
        out_mag = torch.where(use_min2, min2_e, min1_e)
        c2v = (scale * out_sgn * out_mag).clamp(-30.0, 30.0)

    post = L_ch.clone()
    post.index_add_(1, v_idx, c2v)
    return (post < 0).to(torch.uint8)


@torch.no_grad()
def decode_layered_nms(
    graph: SparseLDPCGraph,
    L_ch: torch.Tensor,   # [B, N] channel LLR (0 on punctured bits)
    iters: int = 6,
    scale: float = 0.75,
) -> torch.Tensor:
    """Fast GPU vectorized Layered Normalized Min-Sum (NMS6) iterating over BG1 base-row layers."""
    B, N = L_ch.shape
    dev = L_ch.device
    post = L_ch.clone()
    # Store c2v per base-row block
    c2v_blocks = [torch.zeros((B, rv.numel()), device=dev, dtype=torch.float32) for rv, _ in graph.row_blocks]
    z = graph.z

    for _ in range(iters):
        for bi, (rv, rc) in enumerate(graph.row_blocks):
            E_b = rv.numel()
            if E_b == 0:
                continue
            # Local check index in 0..z-1
            lc = rc - rc.min()
            c2v_old = c2v_blocks[bi]
            v2c = post.index_select(1, rv) - c2v_old

            sgn_e = torch.where(v2c < 0, -torch.ones_like(v2c), torch.ones_like(v2c))
            abs_e = v2c.abs()
            idx_lc = lc.unsqueeze(0).expand(B, E_b)

            neg_cnt = torch.zeros((B, z), device=dev, dtype=torch.int32)
            neg_cnt.index_add_(1, lc, (v2c < 0).to(torch.int32))
            tot_sgn = torch.where((neg_cnt & 1) == 1, -1.0, 1.0)
            out_sgn = tot_sgn.index_select(1, lc) * sgn_e

            min1 = torch.full((B, z), 1e9, device=dev, dtype=torch.float32)
            min1.scatter_reduce_(1, idx_lc, abs_e, reduce="amin", include_self=False)
            min1_e = min1.index_select(1, lc)
            is_min1 = (abs_e <= min1_e + 1e-7)
            min1_cnt = torch.zeros((B, z), device=dev, dtype=torch.int32)
            min1_cnt.index_add_(1, lc, is_min1.to(torch.int32))
            abs_no_min1 = torch.where(is_min1, torch.full_like(abs_e, 1e9), abs_e)
            min2 = torch.full((B, z), 1e9, device=dev, dtype=torch.float32)
            min2.scatter_reduce_(1, idx_lc, abs_no_min1, reduce="amin", include_self=False)
            min2_e = min2.index_select(1, lc)

            use_min2 = is_min1 & (min1_cnt.index_select(1, lc) == 1)
            c2v_new = (scale * out_sgn * torch.where(use_min2, min2_e, min1_e)).clamp(-30.0, 30.0)
            post.index_add_(1, rv, c2v_new - c2v_old)
            c2v_blocks[bi] = c2v_new

    return (post < 0).to(torch.uint8)


if __name__ == "__main__":
    print("=== 5G NR BG1 Fine CN-Degree Curriculum Stages (Z=4) ===")
    for st in get_fine_cn_degree_stages():
        g = build_bg1_submatrix(z=4, m_b_rows=st["m_b_rows"], max_cn_deg=st["max_cn_deg"], shorten_info_cols=st["shorten"])
        print(f"  Stage {st['stage']} ({st['label']:11s}): n={g.n:4d}, m={g.m:4d}, k={g.k:3d}, E={g.v_idx.numel():5d}, "
              f"rate={g.rate:.3f}, CN_deg_hist={g.cn_deg_hist}")
