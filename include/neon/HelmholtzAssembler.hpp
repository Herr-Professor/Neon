#pragma once

#include "neon/BoundaryCondition.hpp"
#include "neon/Config.hpp"
#include "neon/LinearSystem.hpp"
#include "neon/MaterialMap.hpp"
#include "neon/SourceModel.hpp"

namespace neon {

class HelmholtzAssembler {
  public:
    [[nodiscard]] LinearSystem assemble(
        const Grid2D& grid,
        const MaterialMap& materials,
        const AbsorberProfile& absorber_profile,
        const SourceModel& source,
        const PhysicsSpec& physics
    ) const;
};

}  // namespace neon
