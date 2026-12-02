#pragma once

#include <vector>

#include "neon/Config.hpp"
#include "neon/MaterialMap.hpp"

namespace neon {

class StructureBuilder {
  public:
    [[nodiscard]] static MaterialMap build(
        const Grid2D& grid,
        Complex background_permittivity,
        const std::vector<StructureSpec>& structures,
        GeometryAveraging averaging = GeometryAveraging::Staircase
    );
};

}  // namespace neon

