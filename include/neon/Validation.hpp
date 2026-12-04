#pragma once

#include <vector>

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

// One layer of a normal-incidence multilayer stack: complex refractive index
// and physical thickness.
struct Layer {
    Complex refractive_index{1.0, 0.0};
    double thickness{0.0};
};

struct MultilayerSlabAnalyticResult {
    Complex transmission_coefficient{0.0, 0.0};
    Complex reflection_coefficient{0.0, 0.0};
    double transmittance{0.0};
    double reflectance{0.0};
};

// Analytic transfer-matrix solution for a stack of homogeneous layers between
// a uniform incident and exit medium at normal incidence. With a single layer
// this reduces exactly to slabTransmission.
MultilayerSlabAnalyticResult multilayerSlabTransmission(
    double wavelength,
    Complex n_incident,
    Complex n_exit,
    const std::vector<Layer>& layers
);

}  // namespace neon::validation
