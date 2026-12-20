"""Numerical BI-AWGN finite-blocklength references.
  1. PPV Meta-Converse (MC) via a Neyman-Pearson saddlepoint approximation
  2. PPV Normal Approximation (NA) with +0.5*log(n) term (Polyanskiy-Poor-Verdu, TIT 2010)
  3. BI-AWGN RCUs achievability bound (Font-Segura et al., TIT 2018)
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erfc, erfcx


def ebn0_to_sigma(ebn0_db: float, rate: float) -> float:
    snr_lin = (10.0 ** (ebn0_db / 10.0)) * 2.0 * rate
    return math.sqrt(1.0 / snr_lin)


def _gauss_hermite_nodes(order: int = 160):
    x, w = np.polynomial.hermite.hermgauss(order)
    z = np.sqrt(2.0) * x
    p = w / np.sqrt(np.pi)
    return z, p


_GH_Z, _GH_P = _gauss_hermite_nodes(160)


def bi_awgn_info_density_moments(sigma: float):
    """Return (C_nats, V_nats2) for BPSK-AWGN Y = +1 + sigma * Z."""
    y = 1.0 + sigma * _GH_Z
    llr = 2.0 * y / (sigma * sigma)
    info = np.log(2.0) - np.logaddexp(0.0, -llr)
    C = float(np.sum(_GH_P * info))
    V = float(np.sum(_GH_P * (info - C) ** 2))
    return C, V


def _Psi_erfcx(x: float) -> float:
    """Exact Psi(x) = exp(x^2 / 2) * Q(x) = 0.5 * erfcx(x / sqrt(2))."""
    return float(0.5 * erfcx(x / math.sqrt(2.0)))


def _mc_cgf(theta: float, sigma: float):
    """CGF psi(-theta) = log E_P[exp(-theta * i(+1; Y))] for BI-AWGN Meta-Converse.
    Returns (psi, E_tilt[i], Var_tilt[i]).
    """
    y = 1.0 + sigma * _GH_Z
    llr = 2.0 * y / (sigma * sigma)
    info = np.log(2.0) - np.logaddexp(0.0, -llr)
    ex = -theta * info
    m = np.max(ex)
    w = _GH_P * np.exp(ex - m)
    Z0 = float(np.sum(w))
    psi = float(m + math.log(Z0))
    mu = float(np.sum(w * info) / Z0)
    var = float(np.sum(w * (info - mu) ** 2) / Z0)
    return psi, mu, var


def ppv_metaconverse_fer(n: int, k: int, ebn0_db: float) -> float:
    """Saddlepoint approximation to the BI-AWGN PPV meta-converse."""
    rate = k / n
    sigma = ebn0_to_sigma(ebn0_db, rate)
    target_log_beta = -k * math.log(2.0)

    def log_beta(theta: float) -> float:
        psi, mu, var = _mc_cgf(theta, sigma)
        sv = math.sqrt(max(n * var, 1e-18))
        # Under Q_Y, dQ/dP = exp(-i), so tilted at (1 - theta):
        # beta = P_Q(S_n >= n*mu) ≈ exp(n*(psi(-theta) - (1 - theta)*mu)) * Psi((1 - theta)*sv)
        return n * (psi - (1.0 - theta) * mu) + math.log(max(_Psi_erfcx((1.0 - theta) * sv), 1e-300))

    # log_beta(theta) increases as theta increases from 0 to 1? Check signs:
    # At theta -> 0+: mu = C, log_beta ≈ -n C + log Psi(sqrt(n V)).
    # At theta -> 1-: mu = E_Q[i] < 0, log_beta -> log(0.5) ≈ -0.693.
    lb0 = log_beta(1e-7)
    lb1 = log_beta(1.0 - 1e-7)
    if target_log_beta <= lb0:
        # Even at mu = C, beta > 2^{-k} -> rate > capacity -> FER > 0.5
        C, V = bi_awgn_info_density_moments(sigma)
        # Solve beta = 2^{-k} with negative theta (mu > C)
        def lb_neg(th: float) -> float:
            psi, mu, var = _mc_cgf(th, sigma)
            sv = math.sqrt(max(n * var, 1e-18))
            return n * (psi - (1.0 - th) * mu) + math.log(max(_Psi_erfcx((1.0 - th) * sv), 1e-300))
        lo = -5.0
        while lb_neg(lo) > target_log_beta and lo > -50.0:
            lo *= 2.0
        if lb_neg(lo) > target_log_beta:
            return 1.0
        th = brentq(lambda t: lb_neg(t) - target_log_beta, lo, 1e-7, xtol=1e-9)
        psi, mu, var = _mc_cgf(th, sigma)
        sv = math.sqrt(max(n * var, 1e-18))
        # P_P(S_n < n*mu) = 1 - P_P(S_n >= n*mu)
        tail = math.exp(n * (psi + th * mu)) * _Psi_erfcx((-th) * sv)
        return float(max(0.0, min(1.0, 1.0 - tail)))

    if target_log_beta >= lb1:
        return 0.0

    theta_star = brentq(lambda t: log_beta(t) - target_log_beta, 1e-7, 1.0 - 1e-7, xtol=1e-9)
    psi, mu, var = _mc_cgf(theta_star, sigma)
    sv = math.sqrt(max(n * var, 1e-18))
    # eps = P_P(S_n < n*mu) ≈ exp(n*(psi(-theta) + theta*mu)) * Psi(theta*sv)
    eps = math.exp(n * (psi + theta_star * mu)) * _Psi_erfcx(theta_star * sv)
    return float(max(0.0, min(1.0, eps)))


def ppv_normal_approx_fer(n: int, k: int, ebn0_db: float) -> float:
    """BI-AWGN PPV Normal Approximation (with +0.5*log(n) third-order term)."""
    rate = k / n
    sigma = ebn0_to_sigma(ebn0_db, rate)
    C, V = bi_awgn_info_density_moments(sigma)
    arg = (n * C - k * math.log(2.0) + 0.5 * math.log(n)) / math.sqrt(n * V)
    return float(0.5 * erfc(arg / math.sqrt(2.0)))


def _rcus_cumulant_s(s: float, rho: float, sigma: float):
    y = 1.0 + sigma * _GH_Z
    llr = 2.0 * y / (sigma * sigma)
    i_s = np.log(2.0) - np.logaddexp(0.0, -s * llr)
    ex = -rho * i_s
    m = np.max(ex)
    w = _GH_P * np.exp(ex - m)
    Z0 = float(np.sum(w))
    kappa = float(m + math.log(Z0))
    u = -i_s
    mean_u = float(np.sum(w * u) / Z0)
    var_u = float(np.sum(w * (u - mean_u) ** 2) / Z0)
    return kappa, mean_u, var_u


def bi_awgn_rcus_for_s(n: int, k: int, sigma: float, s: float) -> float:
    rate = k / n
    R_nat = rate * math.log(2.0)
    k0, mu0, var0 = _rcus_cumulant_s(s, 0.0, sigma)
    k1, mu1, var1 = _rcus_cumulant_s(s, 1.0, sigma)
    I_s = -mu0
    R_cr = -mu1
    if R_nat >= I_s:
        z = (n * R_nat - n * I_s) / math.sqrt(max(n * var0, 1e-18))
        return float(min(1.0, 1.0 - 0.5 * erfc(z / math.sqrt(2.0))))
    if R_nat <= R_cr:
        expo = n * (k1 + R_nat)
        sv = math.sqrt(max(n * var1, 1e-18))
        return float(min(1.0, math.exp(expo) * (_Psi_erfcx(sv) + _Psi_erfcx(0.0))))
    rho_star = brentq(lambda rho: (-_rcus_cumulant_s(s, rho, sigma)[1]) - R_nat, 1e-9, 1.0 - 1e-9, xtol=1e-10)
    ks, _, vars_ = _rcus_cumulant_s(s, rho_star, sigma)
    expo = n * (ks + rho_star * R_nat)
    sv = math.sqrt(max(n * vars_, 1e-18))
    pref = _Psi_erfcx(rho_star * sv) + _Psi_erfcx((1.0 - rho_star) * sv)
    return float(min(1.0, math.exp(expo) * pref))


def bi_awgn_rcus_bound(n: int, k: int, ebn0_db: float) -> float:
    """BI-AWGN RCUs achievability upper bound (slightly looser than exact RCU by ~0.5*log(n))."""
    rate = k / n
    sigma = ebn0_to_sigma(ebn0_db, rate)
    res = minimize_scalar(
        lambda s: math.log(max(bi_awgn_rcus_for_s(n, k, sigma, s), 1e-300)),
        bounds=(0.45, 1.0),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(math.exp(res.fun))


def find_snr_for_fer(bound_fn, n: int, k: int, target_fer: float, lo: float = -2.0, hi: float = 10.0) -> float:
    return float(
        brentq(
            lambda db: math.log10(max(bound_fn(n, k, db), 1e-300)) - math.log10(target_fer),
            lo, hi, xtol=1e-4,
        )
    )


def compute_bound_table(n: int, k: int, snr_grid: List[float]) -> Dict:
    rows = []
    for db in snr_grid:
        rows.append({
            "ebn0_db": float(db),
            "ppv_mc_fer": ppv_metaconverse_fer(n, k, db),
            "ppv_na_fer": ppv_normal_approx_fer(n, k, db),
            "ppv_rcus_fer": bi_awgn_rcus_bound(n, k, db),
        })
    return {
        "n": n,
        "k": k,
        "rate": k / n,
        "snr_at_fer_1e-2_mc": find_snr_for_fer(ppv_metaconverse_fer, n, k, 1e-2),
        "snr_at_fer_1e-3_mc": find_snr_for_fer(ppv_metaconverse_fer, n, k, 1e-3),
        "snr_at_fer_1e-4_mc": find_snr_for_fer(ppv_metaconverse_fer, n, k, 1e-4),
        "snr_at_fer_1e-3_na": find_snr_for_fer(ppv_normal_approx_fer, n, k, 1e-3),
        "snr_at_fer_1e-4_na": find_snr_for_fer(ppv_normal_approx_fer, n, k, 1e-4),
        "snr_at_fer_1e-3_rcus": find_snr_for_fer(bi_awgn_rcus_bound, n, k, 1e-3),
        "snr_at_fer_1e-4_rcus": find_snr_for_fer(bi_awgn_rcus_bound, n, k, 1e-4),
        "curve": rows,
    }


if __name__ == "__main__":
    for name, n, k in [("eBCH(128,64)", 128, 64), ("BCH(255,131)", 255, 131)]:
        tbl = compute_bound_table(n, k, [1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        print(
            f"{name}:\n"
            f"  PPV-MC  (saddlepoint approximation): 1e-2={tbl['snr_at_fer_1e-2_mc']:.3f} dB | "
            f"1e-3={tbl['snr_at_fer_1e-3_mc']:.3f} dB | 1e-4={tbl['snr_at_fer_1e-4_mc']:.3f} dB\n"
            f"  PPV-NA  (normal approx) : 1e-3={tbl['snr_at_fer_1e-3_na']:.3f} dB | "
            f"1e-4={tbl['snr_at_fer_1e-4_na']:.3f} dB\n"
            f"  PPV-RCUs (achievability): 1e-3={tbl['snr_at_fer_1e-3_rcus']:.3f} dB | "
            f"1e-4={tbl['snr_at_fer_1e-4_rcus']:.3f} dB"
        )
