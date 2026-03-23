#include "neon/MaterialMap.hpp"

namespace neon {

MaterialMap::MaterialMap(const Grid2D& grid, const Complex background_permittivity)
    : grid_(grid),
      background_permittivity_(background_permittivity),
      values_(static_cast<Eigen::Index>(grid.numPoints())) {
    values_.setConstant(background_permittivity_);
}

void MaterialMap::set(const int i, const int j, const Complex value) {
    values_(grid_.index(i, j)) = value;
}

void MaterialMap::add(const int i, const int j, const Complex value) {
    values_(grid_.index(i, j)) += value;
}

Complex MaterialMap::at(const int i, const int j) const { return values_(grid_.index(i, j)); }

const VectorXcd& MaterialMap::values() const noexcept { return values_; }
VectorXcd& MaterialMap::values() noexcept { return values_; }

Complex MaterialMap::backgroundPermittivity() const noexcept { return background_permittivity_; }

}  // namespace neon

