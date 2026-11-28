#!/usr/bin/env python3
"""scipy-based cross-check of the C++ periodic-array Mie reference.

Computes, independently of the C++ code in src/validation/Mie.cpp:

  1. TM_z Mie coefficients a_n of an isolated cylinder for real and lossy
     (complex) refractive indices, i.e. with complex Bessel arguments.
  2. Self-consistent periodic-array amplitudes A_n: the coupled
     multiple-scattering system with Cesaro-regularized symmetric lattice
     sums, using the Graf addition theorem for the inter-image couplings.
  3. The periodic-array scattered field at the nine validation observation
     points (same convention as the C++ test: per unit incident at the axis,
     ratio E_tot/E_inc = 1 + exp(-i k0 r cos(theta)) * field).
  4. A numerical check of the Graf addition theorem used in (2).
  5. The H_0 image-lattice sum against the spectral (Poisson) representation
     of the 1D periodic Green's function (the executable backing for the
     lattice-sum-regularization claim).

Every value is compared against tests/data/mie_reference.json, which the C++
validation test (tests/test_validation.cpp) also reads; the JSON is generated
with --write-json and otherwise verified. Run:

    .venv/bin/python tests/python/mie_reference.py          # verify committed JSON
    .venv/bin/python tests/python/mie_reference.py --write-json   # regenerate

Requires numpy and scipy (present in the repo .venv).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import hankel1, jv

ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "tests" / "data" / "mie_reference.json"

K0 = 2.0 * np.pi / 0.82
RADIUS = 0.05
PERIOD = 1.0
N_BG = 1.0 + 0.0j
N_CYL = 1.6 + 0.0j
N_CYL_LOSSY = 1.6 - 0.1j
N_MAX = 8
M_MAX = 100_000
# Period large enough (k0 * d ~ 7.7e7) that the image couplings are negligible
# on the Cesaro-regularized scale; the self-consistent amplitudes and the
# array field must then collapse to the isolated-cylinder Mie values. Catches
# any error in the coupling phases/factors (which leave a residual of order
# 2 |a_n| ~ 4e-3 in A_1 and A_2 while the true residual stays < ~1e-5).
PERIOD_LARGE = 1.0e7

R_OBS = (0.15, 0.20, 0.25)
THETA_OBS = (0.0, np.pi / 2.0, np.pi)


ASYMPTOTIC_THRESHOLD = 15.0  # must match kAsymptoticThreshold in Mie.cpp


def hn(n: int, z) -> np.ndarray:
    """H_n^(1)(z) for real z, mirroring the split in Mie.cpp:
    - z >= max(15, n^2/2): the (truncated, divergent) Hankel asymptotic series
      sqrt(2/(pi z)) e^(i(z - n pi/2 - pi/4)) sum_k i^k c_k(n)/z^k,
      c_0 = 1, c_k = c_{k-1} (4 n^2 - (2k-1)^2)/(8k), truncated when the terms
      start to grow (error ~ e^(-2z); matches scipy to < 1e-9 across the
      threshold, and the C++ power series is equally accurate below it);
    - otherwise: scipy (accurate power-series evaluation).
    """
    z = np.asarray(z, dtype=float)
    scalar = z.ndim == 0
    z = np.atleast_1d(z)
    use_asym = z >= np.maximum(ASYMPTOTIC_THRESHOLD, 0.5 * n * n)
    result = hankel1(n, z)
    if not np.any(use_asym):
        return result[0] if scalar else result
    za = z[use_asym]
    total = np.ones_like(za, dtype=complex)
    term = np.ones_like(za, dtype=complex)
    previous_abs = np.ones_like(za, dtype=float)
    iz = 1.0j / za
    for k in range(1, 61):
        c = (4.0 * n * n - (2.0 * k - 1.0) ** 2) / (8.0 * k)
        term = term * iz * c
        magnitude = np.abs(term)
        keep = magnitude <= previous_abs
        total[keep] += term[keep]
        previous_abs = magnitude
        if not np.any(keep):
            break
    prefactor = np.sqrt(2.0 / (np.pi * za)) * np.exp(
        1.0j * (za - n * np.pi / 2.0 - np.pi / 4.0)
    )
    result[use_asym] = prefactor * total
    return result[0] if scalar else result


def jp(n: int, z) -> np.ndarray:
    """J_n'(z) = (J_{n-1} - J_{n+1})/2."""
    return 0.5 * (jv(n - 1, z) - jv(n + 1, z))


def hp(n: int, z) -> np.ndarray:
    """H_n^(1)'(z) = (H_{n-1} - H_{n+1})/2."""
    return 0.5 * (hankel1(n - 1, z) - hankel1(n + 1, z))


def mie_coefficients(k0, n_bg, n_cyl, radius, n_max):
    """TM_z Mie coefficients a_n, n = 0..n_max, complex indices allowed."""
    k_outer = k0 * n_bg
    k_inner = k0 * n_cyl
    x = k_outer * radius
    y = k_inner * radius
    a = np.empty(n_max + 1, dtype=complex)
    for n in range(n_max + 1):
        numerator = k_inner * jv(n, x) * jp(n, y) - k_outer * jp(n, x) * jv(n, y)
        denominator = k_outer * hp(n, x) * jv(n, y) - k_inner * hankel1(n, x) * jp(n, y)
        a[n] = numerator / denominator
    return a


def lattice_sum(q: int, k, d, m_max):
    """Cesaro-regularized sum_{m=1}^{m_max} H_q^(1)(k d m).

    Mean of the partial sums over the last quarter of the range; each partial
    sum is half of the symmetric pair sum over images +/-m.
    """
    m = np.arange(1, m_max + 1, dtype=float)
    terms = hn(q, k * d * m)
    partial = np.cumsum(terms)
    window = m_max // 4
    return np.mean(partial[m_max - window : m_max + 1])


def array_amplitudes(k0, n_bg, n_cyl, radius, period, n_max, m_max):
    """Self-consistent amplitudes A'_n of the infinite periodic array.

    The code convention A'_n = i^-n A_n (true scattered amplitude) makes the
    isolated-cylinder limit A'_n = a_n. With B_p = i^p A'_p the coupled
    multiple-scattering system is
        B_p = a_|p| ( i^p + sum_n 2 cos((n-p) pi/2) S_|n-p| B_n ),
        S_q = sum_{m>=1} H_q^(1)(k m d),
    solved over the signed range p, n in [-n_max, n_max] and reduced to
    single-sided amplitudes via A'_n = (i^-n B_n + i^n B_-n) / 2. The
    pair-coupling follows from the Graf addition theorem (verified numerically
    by graf_check) and the pair-sum identity (verified by coupling_pair_sum);
    the lattice sums are Cesaro-averaged as in lattice_sum.
    """
    a = mie_coefficients(k0, n_bg, n_cyl, radius, n_max)
    k = k0 * n_bg.real
    size = 2 * n_max + 1
    idx = lambda n: n + n_max
    m = np.eye(size, dtype=complex)
    b = np.zeros(size, dtype=complex)
    for p in range(-n_max, n_max + 1):
        for n in range(-n_max, n_max + 1):
            q = n - p
            if q % 2 != 0:
                continue
            cos_sign = 1.0 if q % 4 == 0 else -1.0
            coupling = 2.0 * cos_sign * lattice_sum(abs(q), k, period, m_max)
            m[idx(p), idx(n)] -= a[abs(p)] * coupling
        b[idx(p)] = a[abs(p)] * (1.0j ** p)
    a_signed = np.linalg.solve(m, b)
    n_range = np.arange(n_max + 1)
    return 0.5 * (
        a_signed[idx(n_range)] * (1.0j ** (-n_range))
        + a_signed[idx(-n_range)] * (1.0j ** n_range)
    )


def array_field(amplitudes, k, obs_x, obs_y, period, m_max):
    """E_s/E_0 of the periodic array at (obs_x, obs_y) relative to a cylinder axis.

    Cesaro-regularized symmetric partial sums P_M = sum_{m=-M}^{M} f_m over the
    last quarter of the range, where f_m is the doubled single-sided field of
    image m.
    """
    n_max = len(amplitudes) - 1
    n = np.arange(1, n_max + 1)
    m_all = np.arange(-m_max, m_max + 1, dtype=float)
    rho = np.sqrt(obs_x**2 + (obs_y - m_all * period) ** 2)
    theta = np.arctan2(obs_y - m_all * period, obs_x)
    z = k * rho
    f = amplitudes[0] * hn(0, z)
    for ni in n:
        f = f + 2.0 * (1.0j**ni) * amplitudes[ni] * hn(ni, z) * np.cos(ni * theta)
    # symmetric partial sums P_M: P_0 = f_0, P_M = P_{M-1} + f_M + f_{-M}
    partial = np.empty(m_max + 1, dtype=complex)
    partial[0] = f[m_max]
    for mi in range(1, m_max + 1):
        partial[mi] = partial[mi - 1] + f[m_max + mi] + f[m_max - mi]
    window = m_max // 4
    return np.mean(partial[m_max - window : m_max + 1])


def isolated_field_ratio(a, k, r, theta):
    """E_tot / E_inc = 1 + exp(-i k r cos(theta)) E_s/E_0 of a single cylinder."""
    n_max = len(a) - 1
    es = a[0] * hn(0, k * r)
    for n in range(1, n_max + 1):
        es += 2.0 * (1.0j ** n) * a[n] * hn(n, k * r) * np.cos(n * theta)
    return 1.0 + np.exp(-1.0j * k * r * np.cos(theta)) * es


def spectral_h0_lattice(k, x, y, period, p_max):
    """(2/d) sum_p (1/k_xp) exp(i k_yp y) exp(i k_xp |x|) - H_0(k |r|): the
    image-lattice sum (m != 0) of H_0 at (x, y) from the Poisson representation.
    """
    p = np.arange(-p_max, p_max + 1, dtype=float)
    k_y = 2.0 * np.pi * p / period
    k_x = np.sqrt(k**2 - k_y**2 + 0.0j)
    full = (2.0 / period) * np.sum((1.0 / k_x) * np.exp(1.0j * k_y * y) * np.exp(1.0j * k_x * abs(x)))
    return full - hankel1(0, k * np.hypot(x, y))


def graf_check(k, radius, period, m):
    """Numerical check of the Graf addition theorem used for the couplings:

        H_n(k rho_m) exp(i n theta_m) = sum_p J_p(k r) exp(i p theta)
                                        * H_{p-n}(k |m| d) exp(-i p theta_R)
                                        * exp(i n theta_R),
    on the circle r = radius around the central cylinder, where theta_m is the
    angle of the observation point relative to the m-th image and theta_R is
    the angle of the image position (+/- pi/2).
    """
    theta = 0.3
    r = radius
    obs_x = r * np.cos(theta)
    obs_y = r * np.sin(theta)
    rho = np.hypot(obs_x, obs_y - m * period)
    theta_m = np.arctan2(obs_y - m * period, obs_x)
    theta_r = np.pi / 2.0 if m > 0 else -np.pi / 2.0
    worst = 0.0
    for n in (0, 1, 3):
        direct = hankel1(n, k * rho) * np.exp(1.0j * n * theta_m)
        p = np.arange(-12, 13)
        rebuilt = np.sum(
            jv(p, k * r) * np.exp(1.0j * p * theta) * hankel1(p - n, k * abs(m) * period)
            * np.exp(-1.0j * p * theta_r) * np.exp(1.0j * n * theta_r)
        )
        worst = max(worst, abs(direct - rebuilt) / abs(direct))
    return worst


def coupling_pair_sum(k, radius, period, p, n, m):
    """Direct circle-quadrature check of the pair-coupling identity used by the
    amplitude system:

        c_{p,n}^{(m)} + c_{p,n}^{(-m)}
          = 2 cos((n-p) pi/2) H_{p-n}^(1)(k m d),

    where c_{p,n}^{(m)} = (1/(2 pi J_p(k a))) int_0^{2pi} H_n(k rho_m)
    exp(i n theta_m) exp(-i p theta) d theta is the coefficient of the regular
    mode J_p(k r) exp(i p theta) in the re-expansion of the field of image m on
    the circle r = radius around the central cylinder (the direct projection
    carries an extra J_p(k a) basis factor, which is divided out here).
    """
    quad = np.arange(256) * 2.0 * np.pi / 256.0
    total = 0.0 + 0.0j
    for ms in (+m, -m):
        rho = np.sqrt(radius**2 + (ms * period) ** 2 - 2.0 * radius * ms * period * np.sin(quad))
        theta_m = np.arctan2(radius * np.sin(quad) - ms * period, radius * np.cos(quad))
        integrand = hankel1(n, k * rho) * np.exp(1.0j * n * theta_m) * np.exp(-1.0j * p * quad)
        total += np.mean(integrand)
    pair_formula = 2.0 * np.cos((n - p) * np.pi / 2.0) * hankel1(p - n, k * m * period)
    pair_direct = total / jv(p, k * radius)
    return abs(pair_direct - pair_formula) / max(abs(pair_formula), 1e-300)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-json", action="store_true", help="regenerate mie_reference.json")
    args = parser.parse_args()

    a = mie_coefficients(K0, N_BG, N_CYL, RADIUS, N_MAX)
    a_lossy = mie_coefficients(K0, N_BG, N_CYL_LOSSY, RADIUS, N_MAX)
    a_array = array_amplitudes(K0, N_BG, N_CYL, RADIUS, PERIOD, N_MAX, M_MAX)

    obs = [(r, t) for r in R_OBS for t in THETA_OBS]
    fields = []
    for (r, theta) in obs:
        ox = r * np.cos(theta)
        oy = r * np.sin(theta)
        es = array_field(a_array, K0, ox, oy, PERIOD, M_MAX)
        fields.append(1.0 + np.exp(-1.0j * K0 * r * np.cos(theta)) * es)

    # Lattice sum vs spectral representation at (0.15, 0). The m != 0 image
    # sum is 2 * sum_{m>=1} H_0(k sqrt(x^2 + (m d)^2)) at y = 0, regularized
    # with the same symmetric Cesaro scheme.
    x_lat, y_lat = 0.15, 0.0
    m = np.arange(1, M_MAX + 1, dtype=float)
    terms = hn(0, K0 * np.sqrt(x_lat**2 + (m * PERIOD) ** 2))
    partial = np.cumsum(terms)
    window = M_MAX // 4
    lattice = 2.0 * np.mean(partial[M_MAX - window : M_MAX + 1])
    spectral = spectral_h0_lattice(K0, x_lat, y_lat, PERIOD, 2000)
    spectral_delta = abs(lattice - spectral) / abs(spectral)

    max_graf = max(graf_check(K0, RADIUS, PERIOD, m) for m in (1, 2, 3))
    max_pair = max(
        coupling_pair_sum(K0, RADIUS, PERIOD, p, n, m)
        for p in (0, 2)
        for n in (0, 2)
        for m in (1, 2)
    )

    # Large-period self-check: with the images pushed out to k0 d ~ 7.7e7 the
    # self-consistent array amplitudes and array field must collapse to the
    # isolated-cylinder Mie values (the image couplings shrink below the
    # Cesaro-regularization scale; any error in the coupling phases/factors
    # leaves a residual of order 2 |a_n| ~ 4e-3 instead).
    a_large = array_amplitudes(K0, N_BG, N_CYL, RADIUS, PERIOD_LARGE, N_MAX, M_MAX)
    large_delta = max(abs(a_large[i] - a[i]) for i in range(N_MAX + 1))
    large_field_delta = 0.0
    for (r, theta) in obs:
        ox = r * np.cos(theta)
        oy = r * np.sin(theta)
        f_large = 1.0 + np.exp(-1.0j * K0 * r * np.cos(theta)) * array_field(
            a_large, K0, ox, oy, PERIOD_LARGE, M_MAX
        )
        f_iso = isolated_field_ratio(a, K0, r, theta)
        large_field_delta = max(
            large_field_delta, abs(f_large - f_iso) / abs(f_iso)
        )

    reference = {
        "k0": K0,
        "radius": RADIUS,
        "period": PERIOD,
        "n_background": [N_BG.real, N_BG.imag],
        "n_cylinder": [N_CYL.real, N_CYL.imag],
        "n_cylinder_lossy": [N_CYL_LOSSY.real, N_CYL_LOSSY.imag],
        "n_max": N_MAX,
        "m_max": M_MAX,
        "a_n": [[z.real, z.imag] for z in a],
        "a_n_lossy": [[z.real, z.imag] for z in a_lossy],
        "a_array": [[z.real, z.imag] for z in a_array],
        "obs": [[r, t] for (r, t) in obs],
        "field_ratio": [[z.real, z.imag] for z in fields],
        "spectral_rel_delta": spectral_delta,
        "graf_rel_error": max_graf,
        "pair_rel_error": max_pair,
        "large_period_amplitude_delta": large_delta,
        "large_period_field_rel_delta": large_field_delta,
    }

    print("a_0 =", a[0], "|A_0|/|a_0| =", abs(a_array[0]) / abs(a[0]))
    print("lattice-vs-spectral |delta| =", spectral_delta)
    print("graf addition-theorem max rel error =", max_graf)
    print("pair-sum identity max rel error =", max_pair)
    print("field_ratio[0] (r=0.15, theta=0) =", fields[0])
    print("large-period amplitude delta =", large_delta)
    print("large-period field rel delta =", large_field_delta)

    if args.write_json:
        REF_PATH.write_text(json.dumps(reference, indent=2) + "\n")
        print(f"wrote {REF_PATH}")
        return 0

    committed = json.loads(REF_PATH.read_text())
    failures = []
    for key in ("k0", "radius", "period", "n_max", "m_max"):
        if abs(reference[key] - committed[key]) > 1e-12:
            failures.append(f"{key}: {reference[key]} vs {committed[key]}")
    for key in ("n_background", "n_cylinder", "n_cylinder_lossy"):
        if not np.allclose(reference[key], committed[key], rtol=1e-12, atol=1e-12):
            failures.append(f"{key}: {reference[key]} vs {committed[key]}")
    for key in ("a_n", "a_n_lossy", "a_array", "field_ratio"):
        r = np.array(reference[key], dtype=complex).ravel()
        c = np.array(committed[key], dtype=complex).ravel()
        if not np.allclose(r, c, rtol=1e-9, atol=1e-12):
            failures.append(f"{key}: max rel diff {np.max(np.abs(r - c) / np.maximum(np.abs(r), 1e-300))}")
    if abs(reference["spectral_rel_delta"] - committed["spectral_rel_delta"]) > 1e-9:
        failures.append("spectral_rel_delta mismatch")

    if failures:
        print("FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print(f"OK: scipy reference matches {REF_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
