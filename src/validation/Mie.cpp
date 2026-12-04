#include "neon/Mie.hpp"

#include <cmath>
#include <vector>

namespace neon::validation::mie {
namespace {

constexpr int kMaxSeriesTerms = 80;
constexpr double kAsymptoticThreshold = 15.0;

// The power series are accurate (in long double) while the peak term
// (z/2)^(2k)/(k!(k+n)!) ~ e^z stays bounded: the cancellation noise reaches
// ~1e-6 at z ~ 30 and the peak overflows long double for z >> 30 regardless
// of n. The Hankel asymptotic series below is used when it is both valid and
// needed. Numerically the asymptotic matches the exact value to < 1e-9 for
// z >= n^2/2 (and for all z >= 15 when n <= 5), which is where the power
// series has already lost precision.
inline double hankelAsymptoticThreshold(const int n) {
    return std::max(kAsymptoticThreshold, 0.5 * n * n);
}

// The power series are accumulated in long double to survive the
// catastrophic cancellation at moderate |z| (at z ~ 30 the terms peak near
// 1e12 before cancelling to O(1), which would cost ~8 digits in double).
using ComplexL = std::complex<long double>;

std::vector<double> harmonicNumbers(const int count) {
    std::vector<double> h(static_cast<std::size_t>(count) + 1, 0.0);
    for (int i = 1; i <= count; ++i) {
        h[static_cast<std::size_t>(i)] = h[static_cast<std::size_t>(i - 1)] + 1.0 / i;
    }
    return h;
}

// Factorial as double (exact up to 18!).
double factorial(const int n) {
    double result = 1.0;
    for (int i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

Complex iPower(const int n) {
    Complex value = std::pow(Complex(0.0, 1.0), std::abs(n));
    return n < 0 ? std::conj(value) : value;
}

// J_n(z) = sum_k (-1)^k (z/2)^(2k+n) / (k! (k+n)!)
ComplexL besselJSeries(const int n, const ComplexL z) {
    const ComplexL half_z = z / 2.0L;
    const ComplexL half_z_sq = half_z * half_z;

    ComplexL term = std::pow(half_z, n) / static_cast<long double>(factorial(n));
    ComplexL sum = term;
    for (int k = 1; k < kMaxSeriesTerms; ++k) {
        term *= -half_z_sq / (static_cast<long double>(k) * static_cast<long double>(k + n));
        sum += term;
        if (std::abs(term) < 1.0e-18L * std::abs(sum)) {
            break;
        }
    }
    return sum;
}

// Y_0(z) = (2/pi)(ln(z/2)+gamma) J_0(z)
//        + (2/pi) sum_{k>=1} (-1)^(k+1) H_k (z/2)^(2k)/(k!)^2
ComplexL besselY0Series(const ComplexL z) {
    constexpr long double gamma = 0.5772156649015328606L;
    const ComplexL half_z = z / 2.0L;
    const ComplexL half_z_sq = half_z * half_z;
    const ComplexL j0 = besselJSeries(0, z);
    const auto h = harmonicNumbers(kMaxSeriesTerms);

    ComplexL term = half_z_sq;
    ComplexL sum(0.0L, 0.0L);
    for (int k = 1; k < kMaxSeriesTerms; ++k) {
        const long double sign = (k % 2 == 1) ? 1.0L : -1.0L;
        const ComplexL t = sign * h[static_cast<std::size_t>(k)] * term /
                           (static_cast<long double>(factorial(k)) * static_cast<long double>(factorial(k)));
        sum += t;
        term *= half_z_sq;
        if (std::abs(t) < 1.0e-18L * std::abs(sum) && std::abs(sum) > 1.0e-30L) {
            break;
        }
    }

    return (2.0L / neon::kPi) * (std::log(half_z) + gamma) * j0 + (2.0L / neon::kPi) * sum;
}

// Y_n(z) for n >= 1 (Abramowitz & Stegun 9.1.11, gamma included in the
// logarithmic term):
//   (2/pi)(ln(z/2)+gamma) J_n(z)
//   - (1/pi) sum_{k=0}^{n-1} (n-k-1)!/k! (z/2)^(2k-n)
//   - (1/pi) sum_{k>=0} (H_k + H_{n+k}) (-1)^k (z/2)^(2k+n) / (k! (n+k)!)
ComplexL besselYNSeries(const int n, const ComplexL z) {
    constexpr long double gamma = 0.5772156649015328606L;
    const ComplexL half_z = z / 2.0L;
    const ComplexL half_z_sq = half_z * half_z;
    const ComplexL j_n = besselJSeries(n, z);

    ComplexL middle_sum(0.0L, 0.0L);
    for (int k = 0; k < n; ++k) {
        middle_sum += static_cast<long double>(factorial(n - k - 1)) /
                      static_cast<long double>(factorial(k)) * std::pow(half_z, 2 * k - n);
    }

    const auto h = harmonicNumbers(n + kMaxSeriesTerms);
    ComplexL tail_sum(0.0L, 0.0L);
    // term_k = (-1)^k (z/2)^(2k+n) / (k! (n+k)!), alternating sign included.
    ComplexL term = std::pow(half_z, n) / static_cast<long double>(factorial(n));
    for (int k = 0; k < kMaxSeriesTerms; ++k) {
        const ComplexL t =
            (static_cast<long double>(h[static_cast<std::size_t>(k)]) +
             static_cast<long double>(h[static_cast<std::size_t>(n + k)])) *
            term;
        tail_sum += t;
        term *= -half_z_sq / (static_cast<long double>(k + 1) * static_cast<long double>(k + 1 + n));
        if (std::abs(t) < 1.0e-18L * std::abs(tail_sum) && std::abs(tail_sum) > 1.0e-30L) {
            break;
        }
    }

    return (2.0L / neon::kPi) * (std::log(half_z) + gamma) * j_n -
           (1.0L / neon::kPi) * middle_sum - (1.0L / neon::kPi) * tail_sum;
}

// H_n^(1)(z) asymptotic series for real z >= max(15, n^2/2):
//   H_n^(1)(z) = sqrt(2/(pi z)) e^(i(z - n pi/2 - pi/4))
//                sum_{k>=0} i^k c_k(n) / z^k,
//   c_0 = 1,  c_k = c_{k-1} * (4 n^2 - (2k-1)^2) / (8 k).
// The series is divergent and is truncated when the terms start to grow
// (optimal truncation; the remaining error is ~ e^(-2z)).
Complex hankelAsymptoticSeries(const int n, const double z) {
    std::complex<long double> term(1.0L, 0.0L);
    std::complex<long double> total(1.0L, 0.0L);
    const std::complex<long double> iz(0.0L, 1.0L / z);
    long double previous_abs = 1.0L;
    for (int k = 1; k <= 60; ++k) {
        const long double c =
            (4.0L * n * n - (2.0L * k - 1.0L) * (2.0L * k - 1.0L)) / (8.0L * k);
        term *= iz * c;
        const long double magnitude = std::abs(term);
        if (magnitude > previous_abs) {
            break;
        }
        previous_abs = magnitude;
        total += term;
    }
    const std::complex<long double> prefactor =
        std::sqrt(2.0L / (static_cast<long double>(neon::kPi) * z)) *
        std::exp(std::complex<long double>(
            0.0L, z - n * static_cast<long double>(neon::kPi) / 2.0L -
                      static_cast<long double>(neon::kPi) / 4.0L));
    return Complex(prefactor * total);
}

Complex hankel(const int n, const double z) {
    if (n >= 0 && z >= hankelAsymptoticThreshold(n)) {
        return hankelAsymptoticSeries(n, z);
    }
    return besselH1(n, z);
}

// Cesaro-regularized lattice sum sum_{m=1}^{m_max} H_q^(1)(k d m): the mean of
// the partial sums over the last quarter of the range. Each partial sum is a
// symmetric pair sum (images +m and -m together contribute 2 * term_m), so the
// regularization is literally an average of the symmetric partial sums
// sum_{m=-M}^{M} (without the self term, which is not part of the couplings).
Complex latticeSum(const int q, const double k, const double d, const int m_max) {
    Complex total(0.0, 0.0);
    Complex sum(0.0, 0.0);
    int count = 0;
    const int window = m_max / 4;
    for (int m = 1; m <= m_max; ++m) {
        total += hankel(q, k * d * static_cast<double>(m));
        if (m >= m_max - window) {
            sum += total;
            ++count;
        }
    }
    return sum / static_cast<double>(count);
}

// Solves the small dense complex linear system M x = b in place by Gaussian
// elimination with partial pivoting, overwriting M and b with the solution.
void solveLinearSystem(std::vector<std::vector<Complex>>& m, std::vector<Complex>& b) {
    const int n = static_cast<int>(b.size());
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int row = col + 1; row < n; ++row) {
            if (std::abs(m[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]) >
                std::abs(m[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)])) {
                pivot = row;
            }
        }
        std::swap(m[static_cast<std::size_t>(col)], m[static_cast<std::size_t>(pivot)]);
        std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(pivot)]);
        const Complex inv = 1.0 / m[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
        for (int row = col + 1; row < n; ++row) {
            const Complex factor =
                m[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] * inv;
            if (std::abs(factor) < 1.0e-300) {
                continue;
            }
            for (int c = col; c < n; ++c) {
                m[static_cast<std::size_t>(row)][static_cast<std::size_t>(c)] -=
                    factor * m[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)];
            }
            b[static_cast<std::size_t>(row)] -= factor * b[static_cast<std::size_t>(col)];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        Complex acc = b[static_cast<std::size_t>(row)];
        for (int c = row + 1; c < n; ++c) {
            acc -= m[static_cast<std::size_t>(row)][static_cast<std::size_t>(c)] *
                   b[static_cast<std::size_t>(c)];
        }
        b[static_cast<std::size_t>(row)] = acc / m[static_cast<std::size_t>(row)][static_cast<std::size_t>(row)];
    }
}

}  // namespace

Complex besselJ(const int n, const Complex z) {
    if (n < 0) {
        return (n % 2 == 0 ? 1.0 : -1.0) * besselJ(-n, z);
    }
    if (std::imag(z) == 0.0 && std::real(z) < 0.0) {
        return (n % 2 == 0 ? 1.0 : -1.0) * besselJ(n, -z);
    }
    return Complex(besselJSeries(n, ComplexL(z)));
}

Complex besselY(const int n, const Complex z) {
    if (n < 0) {
        return (n % 2 == 0 ? 1.0 : -1.0) * besselY(-n, z);
    }
    if (std::imag(z) == 0.0 && std::real(z) < 0.0) {
        return (n % 2 == 0 ? 1.0 : -1.0) * besselY(n, -z);
    }
    if (n == 0) {
        return Complex(besselY0Series(ComplexL(z)));
    }
    return Complex(besselYNSeries(n, ComplexL(z)));
}

Complex besselH1(const int n, const Complex z) {
    return besselJ(n, z) + Complex(0.0, 1.0) * besselY(n, z);
}

Complex besselJDerivative(const int n, const Complex z) {
    if (n == 0) {
        return -besselJ(1, z);
    }
    return 0.5 * (besselJ(n - 1, z) - besselJ(n + 1, z));
}

Complex besselYDerivative(const int n, const Complex z) {
    if (n == 0) {
        return -besselY(1, z);
    }
    return 0.5 * (besselY(n - 1, z) - besselY(n + 1, z));
}

Complex besselH1Derivative(const int n, const Complex z) {
    if (n == 0) {
        return -besselH1(1, z);
    }
    return 0.5 * (besselH1(n - 1, z) - besselH1(n + 1, z));
}

std::vector<Complex> cylinderTmCoefficients(
    const double k0,
    const Complex n_background,
    const Complex n_cylinder,
    const double radius,
    const int n_max
) {
    const Complex k_outer = k0 * n_background;
    const Complex k_inner = k0 * n_cylinder;
    const Complex x = k_outer * radius;
    const Complex y = k_inner * radius;

    std::vector<Complex> a_n(static_cast<std::size_t>(n_max) + 1);
    for (int n = 0; n <= n_max; ++n) {
        // TM_z coefficients from continuity of E_z and H_phi at r = a:
        //   a_n = [k_in J_n(x) J_n'(y) - k_out J_n'(x) J_n(y)]
        //         / [k_out H_n'(x) J_n(y) - k_in H_n(x) J_n'(y)]
        const Complex numerator = k_inner * besselJ(n, x) * besselJDerivative(n, y) -
                                  k_outer * besselJDerivative(n, x) * besselJ(n, y);
        const Complex denominator = k_outer * besselH1Derivative(n, x) * besselJ(n, y) -
                                    k_inner * besselH1(n, x) * besselJDerivative(n, y);
        a_n[static_cast<std::size_t>(n)] = numerator / denominator;
    }
    return a_n;
}

Complex cylinderTmScatteredField(
    const double k0,
    const Complex n_background,
    const Complex n_cylinder,
    const double radius,
    const double r,
    const double theta,
    const int n_max
) {
    const Complex k_outer = k0 * n_background;
    const Complex z = k_outer * r;

    const std::vector<Complex> a_n = cylinderTmCoefficients(k0, n_background, n_cylinder, radius, n_max);
    // E_s / E_0 = a_0 H_0(z) + 2 sum_{n>=1} i^n a_n H_n(z) cos(n theta), using
    // a_-n = a_n and H_-n^(1) = (-1)^n H_n^(1).
    Complex sum = a_n[0] * besselH1(0, z);
    for (int n = 1; n <= n_max; ++n) {
        sum += 2.0 * iPower(n) * a_n[static_cast<std::size_t>(n)] * besselH1(n, z) *
               std::cos(static_cast<double>(n) * theta);
    }
    return sum;
}

std::vector<Complex> cylinderTmArrayAmplitudes(
    const double k0,
    const Complex n_background,
    const Complex n_cylinder,
    const double radius,
    const double period,
    const int n_max,
    const int m_max
) {
    const double k = std::real(k0 * n_background);
    const std::vector<Complex> a =
        cylinderTmCoefficients(k0, n_background, n_cylinder, radius, n_max);

    // Couplings between azimuthal modes of the central cylinder and the
    // images. With signed orders p, n in [-n_max, n_max] the Graf addition
    // theorem (verified numerically in tests/python/mie_reference.py) gives
    // the pair-coupling of the mode-p regular wave from image +/-m
    //   c_{p,n}^{(m)} + c_{p,n}^{(-m)}
    //     = 2 cos((n-p) pi/2) H_{p-n}^(1)(k m d),
    // so only even n-p couple (H_{p-n} = H_{|n-p|} for even n-p). The
    // amplitudes follow the code convention A'_n = i^-n A_n (true scattered
    // amplitude), in which the isolated-cylinder limit is A'_n = a_n. With
    // B_p = i^p A'_p the self-consistency system is
    // B_p = a_|p| ( i^p + sum_n 2 cos((n-p) pi/2) S_|n-p| B_n ),
    // S_q = sum_{m>=1} H_q^(1)(k m d), solved exactly over the signed range
    // and reduced to single-sided A'_n via
    //   A'_n = ( i^-n B_n + i^n B_-n ) / 2
    // (the physical reflection symmetry of the array gives A'_-n = A'_n,
    // i.e. B_-n = (-1)^n B_n, making the recovery exact).
    const int size = 2 * n_max + 1;
    const auto idx = [n_max](const int n) { return n + n_max; };
    std::vector<std::vector<Complex>> m(
        static_cast<std::size_t>(size),
        std::vector<Complex>(static_cast<std::size_t>(size), Complex(0.0, 0.0))
    );
    std::vector<Complex> b(static_cast<std::size_t>(size), Complex(0.0, 0.0));
    for (int p = -n_max; p <= n_max; ++p) {
        m[static_cast<std::size_t>(idx(p))][static_cast<std::size_t>(idx(p))] = Complex(1.0, 0.0);
        for (int n = -n_max; n <= n_max; ++n) {
            const int q = n - p;
            if (q % 2 != 0) {
                continue;
            }
            const double cos_sign = (q % 4 == 0) ? 1.0 : -1.0;  // cos((n-p) pi/2)
            const Complex coupling =
                2.0 * cos_sign * latticeSum(std::abs(q), k, period, m_max);
            m[static_cast<std::size_t>(idx(p))][static_cast<std::size_t>(idx(n))] -=
                a[static_cast<std::size_t>(std::abs(p))] * coupling;
        }
        b[static_cast<std::size_t>(idx(p))] =
            a[static_cast<std::size_t>(std::abs(p))] * iPower(p);
    }
    solveLinearSystem(m, b);

    // The truncated signed system is invariant under (n, p) -> (-n, -p), so
    // its solution has A'_-n = A'_n (B_-n = (-1)^n B_n); recover the
    // single-sided amplitudes with the phase A'_n = i^-n B_n and symmetrize
    // against roundoff.
    std::vector<Complex> amplitudes(static_cast<std::size_t>(n_max) + 1);
    for (int n = 0; n <= n_max; ++n) {
        amplitudes[static_cast<std::size_t>(n)] =
            0.5 * (b[static_cast<std::size_t>(idx(n))] * iPower(-n) +
                   b[static_cast<std::size_t>(idx(-n))] * iPower(n));
    }
    return amplitudes;
}

Complex cylinderTmArrayField(
    const std::vector<Complex>& amplitudes,
    const double k,
    const double obs_x,
    const double obs_y,
    const double y_period,
    const int m_max
) {
    const int n_max = static_cast<int>(amplitudes.size()) - 1;

    // Field of the m-th image at the observation point:
    //   f_m = A_0 H_0(k rho_m) + 2 sum_{n>=1} i^n A_n H_n(k rho_m) cos(n theta_m),
    // with (rho_m, theta_m) measured from the image center (0, m * period).
    const auto image_field = [&](const int m) {
        const double rho = std::hypot(obs_x, obs_y - static_cast<double>(m) * y_period);
        const double theta = std::atan2(obs_y - static_cast<double>(m) * y_period, obs_x);
        const double z = k * rho;
        Complex term = amplitudes[0] * hankel(0, z);
        for (int n = 1; n <= n_max; ++n) {
            term += 2.0 * iPower(n) * amplitudes[static_cast<std::size_t>(n)] *
                    hankel(n, z) * std::cos(static_cast<double>(n) * theta);
        }
        return term;
    };

    // Cesaro-regularized symmetric partial sums P_M = sum_{m=-M}^{M} f_m
    // (P_0 = f_0), averaged over the last quarter of the range.
    std::vector<Complex> partial(static_cast<std::size_t>(m_max) + 1);
    partial[0] = image_field(0);
    for (int m = 1; m <= m_max; ++m) {
        partial[static_cast<std::size_t>(m)] =
            partial[static_cast<std::size_t>(m - 1)] + image_field(m) + image_field(-m);
    }
    const int window = m_max / 4;
    Complex sum(0.0, 0.0);
    for (int m = m_max - window; m <= m_max; ++m) {
        sum += partial[static_cast<std::size_t>(m)];
    }
    return sum / static_cast<double>(window + 1);
}

}  // namespace neon::validation::mie
