#include "neon/BoundaryCondition.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace neon {
namespace {

std::vector<Complex> buildIdentityProfile(const int size) {
    return std::vector<Complex>(static_cast<std::size_t>(std::max(0, size)), Complex(1.0, 0.0));
}

}  // namespace

AbsorbingLayer::AbsorbingLayer(AbsorbingLayerConfig config) : config_(std::move(config)) {}

void AbsorbingLayer::apply(const Grid2D& grid, MaterialMap& materials) const {
    if (!config_.enabled || config_.mode != AbsorberMode::Sponge || config_.sponge.cells <= 0 ||
        config_.sponge.strength <= 0.0) {
        return;
    }

    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const double weight = spongeWeightAt(grid, i, j);
            if (weight > 0.0) {
                materials.add(i, j, Complex(0.0, config_.sponge.strength * weight));
            }
        }
    }
}

AbsorberProfile AbsorbingLayer::buildProfile(const Grid2D& grid) const {
    AbsorberProfile profile;
    profile.mode = config_.enabled ? config_.mode : AbsorberMode::None;
    profile.sx_center = buildIdentityProfile(grid.nx());
    profile.sy_center = buildIdentityProfile(grid.ny());
    profile.sx_half = buildIdentityProfile(grid.nx() - 1);
    profile.sy_half = buildIdentityProfile(grid.ny() - 1);

    if (!config_.enabled || config_.mode != AbsorberMode::PML || config_.pml.cells <= 0 ||
        config_.pml.max_stretch <= 0.0) {
        return profile;
    }

    for (int i = 0; i < grid.nx(); ++i) {
        const double weight = axisWeight(static_cast<double>(i), grid.nx(), config_.pml.cells);
        profile.sx_center[static_cast<std::size_t>(i)] = stretchFromWeight(weight);
    }
    for (int i = 0; i < grid.nx() - 1; ++i) {
        const double weight = axisWeight(static_cast<double>(i) + 0.5, grid.nx(), config_.pml.cells);
        profile.sx_half[static_cast<std::size_t>(i)] = stretchFromWeight(weight);
    }

    // With periodic y-boundaries there are no y-walls to absorb and the y-stretch
    // would break the uniformity of the seam; keep the y-profiles identity.
    if (grid.periodicY()) {
        return profile;
    }

    for (int j = 0; j < grid.ny(); ++j) {
        const double weight = axisWeight(static_cast<double>(j), grid.ny(), config_.pml.cells);
        profile.sy_center[static_cast<std::size_t>(j)] = stretchFromWeight(weight);
    }
    for (int j = 0; j < grid.ny() - 1; ++j) {
        const double weight = axisWeight(static_cast<double>(j) + 0.5, grid.ny(), config_.pml.cells);
        profile.sy_half[static_cast<std::size_t>(j)] = stretchFromWeight(weight);
    }

    return profile;
}

std::string AbsorbingLayer::description() const {
    if (!config_.enabled || config_.mode == AbsorberMode::None) {
        return "absorber=none";
    }

    std::ostringstream buffer;
    if (config_.mode == AbsorberMode::Sponge) {
        buffer << "absorber=sponge(cells=" << config_.sponge.cells
               << ", strength=" << config_.sponge.strength
               << ", order=" << config_.sponge.polynomial_order << ")";
        return buffer.str();
    }

    buffer << "absorber=scalar_pml(cells=" << config_.pml.cells
           << ", max_stretch=" << config_.pml.max_stretch
           << ", order=" << config_.pml.polynomial_order << ")";
    return buffer.str();
}

const AbsorbingLayerConfig& AbsorbingLayer::config() const noexcept { return config_; }

double AbsorbingLayer::spongeWeightAt(const Grid2D& grid, const int i, const int j) const {
    const int d_left = i;
    const int d_right = grid.nx() - 1 - i;
    const int d_bottom = grid.periodicY() ? std::max(config_.sponge.cells, grid.ny()) : j;
    const int d_top =
        grid.periodicY() ? std::max(config_.sponge.cells, grid.ny()) : grid.ny() - 1 - j;
    const int d_min = std::min(std::min(d_left, d_right), std::min(d_bottom, d_top));

    if (d_min >= config_.sponge.cells) {
        return 0.0;
    }

    const double eta = static_cast<double>(config_.sponge.cells - d_min) /
                       static_cast<double>(std::max(1, config_.sponge.cells));
    return std::pow(eta, static_cast<double>(std::max(1, config_.sponge.polynomial_order)));
}

double AbsorbingLayer::axisWeight(const double position_index, const int size, const int cells) const {
    if (cells <= 0 || size < 2) {
        return 0.0;
    }

    const double max_index = static_cast<double>(size - 1);
    const double distance = std::min(position_index, max_index - position_index);
    if (distance >= static_cast<double>(cells)) {
        return 0.0;
    }

    const double eta = (static_cast<double>(cells) - distance) / static_cast<double>(cells);
    return std::pow(eta, static_cast<double>(std::max(1, config_.pml.polynomial_order)));
}

Complex AbsorbingLayer::stretchFromWeight(const double weight) const {
    return Complex(1.0, config_.pml.max_stretch * weight);
}

}  // namespace neon
