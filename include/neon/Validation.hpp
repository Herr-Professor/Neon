#pragma once

#include "neon/Types.hpp"

namespace neon::validation {

struct SlabAnalyticResult {
    double transmittance{0.0};
    double reflectance{0.0};
};

SlabAnalyticResult slabTransmission(
    double wavelength,
    Complex n_incident,
    Complex n_slab,
    Complex n_exit,
    double thickness
);

}  // namespace neon::validation
