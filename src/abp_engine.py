"""Python ctypes wrapper around the OpenMP bit-packed C++ ABP/OSD engine."""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cpp", "libabp_osd.so")


def _load_lib() -> ctypes.CDLL:
    if not os.path.exists(_LIB_PATH):
        raise FileNotFoundError(
            f"Compiled C++ library not found at {_LIB_PATH}. "
            f"Run: g++ -O3 -march=native -fopenmp -shared -fPIC cpp/abp_osd.cpp -o cpp/libabp_osd.so"
        )
    lib = ctypes.CDLL(_LIB_PATH)

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.mrb_ge_batch.argtypes = [
        c_u8_p, c_f32_p, c_u8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_u8_p, c_i32_p, c_i32_p,
    ]
    lib.mrb_ge_batch.restype = ctypes.c_double

    lib.osd_batch.argtypes = [
        c_u8_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_u8_p,
    ]
    lib.osd_batch.restype = ctypes.c_double

    lib.multi_basis_osd_batch.argtypes = [
        c_u8_p, c_f32_p, c_f32_p,
        c_u8_p, c_i32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_u8_p,
    ]
    lib.multi_basis_osd_batch.restype = ctypes.c_double

    lib.classical_abp_batch.argtypes = [
        c_u8_p, c_f32_p, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_i32_p, c_f32_p,
    ]
    lib.classical_abp_batch.restype = ctypes.c_double

    lib.multi_round_abp_batch.argtypes = [
        c_u8_p, c_f32_p, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_i32_p,
    ]
    lib.multi_round_abp_batch.restype = ctypes.c_double

    lib.stage_a_cert_batch.argtypes = [
        c_u8_p, c_f32_p, c_u8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_u8_p, c_f32_p,
    ]
    lib.stage_a_cert_batch.restype = None

    return lib


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def mrb_ge_batch(
    H: np.ndarray,
    abs_rel: np.ndarray,
    hard_b: np.ndarray,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Row-only full F2 MRB Gaussian elimination in original column coordinates.

    Returns: (H_mrb [B,M,N], syn [B,M], lrb_cols [B,M], mrb_cols [B,K], elapsed_us)
    """
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    abs_c = np.ascontiguousarray(abs_rel, dtype=np.float32)
    hb_c = np.ascontiguousarray(hard_b, dtype=np.uint8)
    M, N = H_c.shape
    B = abs_c.shape[0]
    K = N - M
    assert abs_c.shape == (B, N) and hb_c.shape == (B, N)

    H_out = np.empty((B, M, N), dtype=np.uint8)
    syn_out = np.empty((B, M), dtype=np.uint8)
    lrb_out = np.empty((B, M), dtype=np.int32)
    mrb_out = np.empty((B, K), dtype=np.int32)

    elapsed_us = lib.mrb_ge_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        abs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        B, M, N, num_threads,
        H_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        syn_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lrb_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mrb_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return H_out, syn_out, lrb_out, mrb_out, float(elapsed_us)


def osd_batch(
    H: np.ndarray,
    y_ch: np.ndarray,
    order: int,
    d_min: int = 0,
    L_dec: Optional[np.ndarray] = None,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run OSD-order (0..4). If L_dec is given, MRB is ordered by |L_dec| while ML score uses y_ch."""
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_ch, dtype=np.float32)
    M, N = H_c.shape
    B = y_c.shape[0]
    if L_dec is not None:
        L_c = np.ascontiguousarray(L_dec, dtype=np.float32)
        L_ptr = L_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        L_c = None
        L_ptr = ctypes.POINTER(ctypes.c_float)()

    out_cw = np.empty((B, N), dtype=np.uint8)
    out_cert = np.empty((B,), dtype=np.uint8)

    elapsed_us = lib.osd_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        L_ptr,
        B, M, N, order, d_min, num_threads,
        out_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_cert.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out_cw, out_cert, float(elapsed_us)


def multi_basis_osd_batch(
    H: np.ndarray,
    y_ch: np.ndarray,
    L_traj: np.ndarray,
    order: int,
    d_min: int = 0,
    H_mrb_traj: Optional[np.ndarray] = None,
    lrb_traj: Optional[np.ndarray] = None,
    mrb_traj: Optional[np.ndarray] = None,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run OSD-order across T bases (reusing H_mrb_traj if supplied; zero extra GE)."""
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_ch, dtype=np.float32)
    Lt_c = np.ascontiguousarray(L_traj, dtype=np.float32)
    M, N = H_c.shape
    B, T, _ = Lt_c.shape

    if H_mrb_traj is not None and lrb_traj is not None and mrb_traj is not None:
        Hm_c = np.ascontiguousarray(H_mrb_traj, dtype=np.uint8)
        lr_c = np.ascontiguousarray(lrb_traj, dtype=np.int32)
        mr_c = np.ascontiguousarray(mrb_traj, dtype=np.int32)
        Hm_p = Hm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        lr_p = lr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        mr_p = mr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        Hm_c = lr_c = mr_c = None
        Hm_p = ctypes.POINTER(ctypes.c_uint8)()
        lr_p = ctypes.POINTER(ctypes.c_int32)()
        mr_p = ctypes.POINTER(ctypes.c_int32)()

    out_cw = np.empty((B, N), dtype=np.uint8)
    out_cert = np.empty((B,), dtype=np.uint8)

    elapsed_us = lib.multi_basis_osd_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Lt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Hm_p, lr_p, mr_p,
        B, T, M, N, order, d_min, num_threads,
        out_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_cert.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out_cw, out_cert, float(elapsed_us)


def classical_abp_batch(
    H: np.ndarray,
    y_ch: np.ndarray,
    sigma: float,
    T: int,
    alpha: float,
    osd_order: int = -1,
    d_min: int = 0,
    num_threads: int = 8,
    return_L: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """Run Classical Jiang-Narayanan ABP (osd_order=-1 for Pure ABP, >=0 for ABP+OSD-order)."""
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_ch, dtype=np.float32)
    M, N = H_c.shape
    B = y_c.shape[0]

    out_cw = np.empty((B, N), dtype=np.uint8)
    out_ge = np.empty((B,), dtype=np.int32)
    if return_L:
        out_L = np.empty((B, N), dtype=np.float32)
        L_ptr = out_L.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        out_L = None
        L_ptr = ctypes.POINTER(ctypes.c_float)()

    elapsed_us = lib.classical_abp_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(sigma), B, M, N, T, float(alpha), osd_order, d_min, num_threads,
        out_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_ge.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        L_ptr,
    )
    return out_cw, out_ge, out_L, float(elapsed_us)


def multi_round_abp_batch(
    H: np.ndarray,
    y_ch: np.ndarray,
    sigma: float,
    N_out: int = 4,
    N_in: int = 10,
    alpha: float = 0.1,
    jitter_scale: float = 0.35,
    osd_order: int = 1,
    d_min: int = 0,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Stronger multi-round restarted Jiang-Narayanan ABP (N_out x N_in + OSD)."""
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_ch, dtype=np.float32)
    M, N = H_c.shape
    B = y_c.shape[0]
    out_cw = np.empty((B, N), dtype=np.uint8)
    out_ge = np.empty((B,), dtype=np.int32)
    elapsed_us = lib.multi_round_abp_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(sigma), B, M, N, N_out, N_in, float(alpha), float(jitter_scale),
        osd_order, d_min, num_threads,
        out_cw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_ge.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return out_cw, out_ge, float(elapsed_us)


def stage_a_cert_batch(
    H: np.ndarray,
    y_ch: np.ndarray,
    cand_cw: np.ndarray,
    d_min: int,
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute syndrome-zero, exact Kaneko ML cert, and channel discrepancy for Stage-A candidates."""
    lib = get_lib()
    H_c = np.ascontiguousarray(H, dtype=np.uint8)
    y_c = np.ascontiguousarray(y_ch, dtype=np.float32)
    c_c = np.ascontiguousarray(cand_cw, dtype=np.uint8)
    M, N = H_c.shape
    B = y_c.shape[0]
    syn_zero = np.empty((B,), dtype=np.uint8)
    kaneko = np.empty((B,), dtype=np.uint8)
    disc = np.empty((B,), dtype=np.float32)
    lib.stage_a_cert_batch(
        H_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        B, M, N, d_min, num_threads,
        syn_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        kaneko.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        disc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return syn_zero, kaneko, disc
