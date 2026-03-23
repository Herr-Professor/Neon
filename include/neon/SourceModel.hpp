#pragma once

#include <memory>
#include <string>

#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/Types.hpp"

namespace neon {

class SourceModel {
  public:
    virtual ~SourceModel() = default;

    virtual void addToRhs(
        const Grid2D& grid,
        Complex background_permittivity,
        double wavelength,
        VectorXcd& rhs
    ) const = 0;

    [[nodiscard]] virtual std::string description() const = 0;
};

std::unique_ptr<SourceModel> makeSourceModel(const SourceSpec& spec);

}  // namespace neon

