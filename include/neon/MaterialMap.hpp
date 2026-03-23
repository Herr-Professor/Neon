#pragma once

#include "neon/Grid2D.hpp"
#include "neon/Types.hpp"

namespace neon {

class MaterialMap {
  public:
    MaterialMap(const Grid2D& grid, Complex background_permittivity);

    void set(int i, int j, Complex value);
    void add(int i, int j, Complex value);
    [[nodiscard]] Complex at(int i, int j) const;
    [[nodiscard]] const VectorXcd& values() const noexcept;
    [[nodiscard]] VectorXcd& values() noexcept;
    [[nodiscard]] Complex backgroundPermittivity() const noexcept;

  private:
    Grid2D grid_;
    Complex background_permittivity_;
    VectorXcd values_;
};

}  // namespace neon

