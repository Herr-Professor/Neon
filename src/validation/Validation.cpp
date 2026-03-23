#include "neon/Validation.hpp"

#include <cmath>

namespace neon::validation {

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

}  // namespace neon::validation

