#pragma once

#include "neon/Types.hpp"

namespace neon::validation::mie {

// Cylindrical Bessel functions of the first and second kind, integer order
// and complex argument, computed by convergent power series (Abramowitz &
// Stegun 9.1.10, 9.1.11). The series converge for all finite arguments but
// converge fastest for small-to-moderate |z|, which covers the 2D TM cylinder
// validation cases (size parameter k0 * a ~ 0.4). For real z the results are
// real; for complex z the principal branch of the logarithm is used.
Complex besselJ(int n, Complex z);
Complex besselY(int n, Complex z);
Complex besselH1(int n, Complex z);  // H_n^(1)(z) = J_n(z) + i Y_n(z)
Complex besselJDerivative(int n, Complex z);
Complex besselYDerivative(int n, Complex z);
Complex besselH1Derivative(int n, Complex z);

// TM_z Mie coefficients a_n of a homogeneous circular cylinder with the
// electric field parallel to the axis (continuity of E_z and H_phi at r = a).
// The cylinder and background refractive indices may be complex (absorptive
// media); the Bessel arguments k0 * n * radius are complex in that case.
std::vector<Complex> cylinderTmCoefficients(
    double k0,
    Complex n_background,
    Complex n_cylinder,
    double radius,
    int n_max
);

// Complex scattered field (per unit incident amplitude at the cylinder axis)
// of a homogeneous circular cylinder under TM_z plane-wave incidence, at the
// observation point (r, theta) relative to the cylinder axis. The azimuthal
// sum over all integer orders is reduced, using a_-n = a_n and
// H_-n^(1) = (-1)^n H_n^(1), to the doubled single-sided form:
//   E_s / E_0 = a_0 H_0^(1)(z) + 2 sum_{n>=1} i^n a_n H_n^(1)(z) cos(n theta),
//   z = k0 * n_bg * r.
// The total-field ratio at the observation point is
// E_tot / E_inc = 1 + exp(-i k0 n_bg r cos(theta)) * cylinderTmScatteredField(...).
// The sum truncates at n_max; small cylinders (k0 * n_bg * radius < 1) need
// only a handful of terms.
Complex cylinderTmScatteredField(
    double k0,
    Complex n_background,
    Complex n_cylinder,
    double radius,
    double r,
    double theta,
    int n_max
);

// Self-consistent TM_z scattering amplitudes A'_n of the infinite periodic
// array of identical cylinders (period `period` along y, background index
// assumed lossless) under unit plane-wave incidence along +x. The code
// convention A'_n = i^-n A_n (true scattered amplitude) makes the isolated
// cylinder limit A'_n = a_n. With B_p = i^p A'_p the coupled multiple-
// scattering system is
//   B_p = a_|p| ( i^p + sum_n 2 cos((n-p) pi/2) S_|n-p| B_n ),
//   S_q = sum_{m>=1} H_q^(1)(k0 m period),
// where the pair-coupling of the mode-p regular wave from the image pair
// +/-m follows from the Graf addition theorem (verified numerically against
// scipy and a direct circle quadrature in tests/python/mie_reference.py).
// The S_q are conditionally convergent for real k0 and are evaluated as the
// Cesaro average of the symmetric partial sums (the physical radiation-
// condition value, checked against the spectral representation in
// tests/python/mie_reference.py). The signed system over p, n in [-n_max,
// n_max] is solved exactly and reduced to single-sided amplitudes via
// A'_n = (i^-n B_n + i^n B_-n) / 2 (the array reflection symmetry gives
// A'_-n = A'_n, i.e. B_-n = (-1)^n B_n).
std::vector<Complex> cylinderTmArrayAmplitudes(
    double k0,
    Complex n_background,
    Complex n_cylinder,
    double radius,
    double period,
    int n_max,
    int m_max
);

// Scattered field of the periodic array with the given self-consistent
// amplitudes A_n at the observation point (obs_x, obs_y) relative to a
// cylinder axis, per unit incident amplitude at that axis:
//   E_s / E_0 = sum_m [ A_0 H_0^(1)(k rho_m)
//                       + 2 sum_{n>=1} i^n A_n H_n^(1)(k rho_m) cos(n theta_m) ],
// where (rho_m, theta_m) are the polar coordinates of the observation point
// relative to the m-th image (at (0, m period)) and k is the background
// wavenumber. The image sum is conditionally convergent and is evaluated as
// the Cesaro average of the symmetric partial sums sum_{m=-M}^{M} (M up to
// m_max); H_n^(1) is evaluated by the (long-double) power series for small
// z and by the truncated Hankel asymptotic series for z >= 15, n <= 5.
// The total-field ratio at the observation point is
// E_tot / E_inc = 1 + exp(-i k obs_x) * cylinderTmArrayField(...).
Complex cylinderTmArrayField(
    const std::vector<Complex>& amplitudes,
    double k,
    double obs_x,
    double obs_y,
    double y_period,
    int m_max
);

}  // namespace neon::validation::mie
