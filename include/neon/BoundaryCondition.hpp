#pragma once

#include <string>
#include <vector>

#include "neon/Config.hpp"
#include "neon/MaterialMap.hpp"
#include "neon/Types.hpp"

namespace neon {

struct AbsorberProfile {
    AbsorberMode mode{AbsorberMode::None};
    std::vector<Complex> sx_center;
    std::vector<Complex> sy_center;
    std::vector<Complex> sx_half;
    std::vector<Complex> sy_half;

    [[nodiscard]] bool usesPml() const noexcept { return mode == AbsorberMode::PML; }
};

class AbsorbingLayer {
  public:
    explicit AbsorbingLayer(AbsorbingLayerConfig config);

    void apply(const Grid2D& grid, MaterialMap& materials) const;
    [[nodiscard]] AbsorberProfile buildProfile(const Grid2D& grid) const;
    [[nodiscard]] std::string description() const;
    [[nodiscard]] const AbsorbingLayerConfig& config() const noexcept;

  private:
    [[nodiscard]] double spongeWeightAt(const Grid2D& grid, int i, int j) const;
    [[nodiscard]] double axisWeight(double position_index, int size, int cells) const;
    [[nodiscard]] Complex stretchFromWeight(double weight) const;

    AbsorbingLayerConfig config_;
};

}  // namespace neon
