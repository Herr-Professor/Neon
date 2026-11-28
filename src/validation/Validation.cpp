#include "neon/Validation.hpp"

#include <cmath>

namespace neon::validation {
namespace {

// 2x2 matrix for a single homogeneous layer with the transfer-matrix method
// (normal incidence): [E+_in; E-_in] = M_layer [E+_out; E-_out], with
//   M_layer = M_int(0,1) M_prop(1) M_int(1,2) ... M_int(N-1,N)
// where each interface matrix uses the Fresnel coefficients at the discrete
// index step and the propagation matrix accumulates the layer phase.
struct Mat2 {
    Complex a{0.0, 0.0};
    Complex b{0.0, 0.0};
    Complex c{0.0, 0.0};
    Complex d{0.0, 0.0};
};

Mat2 multiply(const Mat2& left, const Mat2& right) {
    return {left.a * right.a + left.b * right.c, left.a * right.b + left.b * right.d,
            left.c * right.a + left.d * right.c, left.c * right.b + left.d * right.d};
}

Mat2 interfaceMatrix(const Complex n_left, const Complex n_right) {
    const Complex t = (2.0 * n_left) / (n_left + n_right);
    const Complex r = (n_left - n_right) / (n_left + n_right);
    return {1.0 / t, r / t, r / t, 1.0 / t};
}

Mat2 propagationMatrix(const double wavelength, const Complex n, const double thickness) {
    const Complex phase = (2.0 * kPi / wavelength) * n * thickness;
    const Complex e_minus = std::exp(Complex(0.0, -1.0) * phase);
    const Complex e_plus = std::exp(Complex(0.0, 1.0) * phase);
    return {e_minus, Complex(0.0, 0.0), Complex(0.0, 0.0), e_plus};
}

}  // namespace

SlabAnalyticResult slabTransmission(
    const double wavelength,
    const Complex n_incident,
    const Complex n_slab,
    const Complex n_exit,
    const double thickness
) {
    const Complex r01 = (n_incident - n_slab) / (n_incident + n_slab);
    const Complex r12 = (n_slab - n_exit) / (n_slab + n_exit);
    const Complex t01 = (2.0 * n_incident) / (n_incident + n_slab);
    const Complex t12 = (2.0 * n_slab) / (n_slab + n_exit);
    const Complex phase = (2.0 * kPi / wavelength) * n_slab * thickness;
    const Complex exponential = std::exp(Complex(0.0, 1.0) * phase);
    const Complex denominator = Complex(1.0, 0.0) + r01 * r12 * exponential * exponential;

    const Complex t = (t01 * t12 * exponential) / denominator;
    const Complex r = (r01 + r12 * exponential * exponential) / denominator;

    const double incident_scale = std::max(1.0e-12, std::real(n_incident));
    const double exit_scale = std::max(0.0, std::real(n_exit));

    return {
        .transmittance = (exit_scale / incident_scale) * std::norm(t),
        .reflectance = std::norm(r),
    };
}

MultilayerSlabAnalyticResult multilayerSlabTransmission(
    const double wavelength,
    const Complex n_incident,
    const Complex n_exit,
    const std::vector<Layer>& layers
) {
    if (layers.empty()) {
        return {};
    }

    Mat2 matrix = interfaceMatrix(n_incident, layers.front().refractive_index);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        matrix = multiply(matrix, propagationMatrix(wavelength, layers[i].refractive_index,
                                                    layers[i].thickness));
        const Complex n_right =
            (i + 1 < layers.size()) ? layers[i + 1].refractive_index : n_exit;
        matrix = multiply(matrix, interfaceMatrix(layers[i].refractive_index, n_right));
    }

    // With [E+_0; E-_0] = M [E+_N; E-_N] and no backward wave in the exit
    // medium: r = M.c / M.a, t = 1 / M.a.
    const Complex t = 1.0 / matrix.a;
    const Complex r = matrix.c / matrix.a;

    const double incident_scale = std::max(1.0e-12, std::real(n_incident));
    const double exit_scale = std::max(0.0, std::real(n_exit));

    return {
        .transmission_coefficient = t,
        .reflection_coefficient = r,
        .transmittance = (exit_scale / incident_scale) * std::norm(t),
        .reflectance = std::norm(r),
    };
}

}  // namespace neon::validation

