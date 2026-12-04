#pragma once

#include <cstddef>

#include "neon/Config.hpp"

namespace neon {

class Grid2D {
  public:
    explicit Grid2D(const GridSpec& spec);

    [[nodiscard]] int nx() const noexcept;
    [[nodiscard]] int ny() const noexcept;
    [[nodiscard]] double dx() const noexcept;
    [[nodiscard]] double dy() const noexcept;
    [[nodiscard]] double originX() const noexcept;
    [[nodiscard]] double originY() const noexcept;
    [[nodiscard]] double x(int i) const;
    [[nodiscard]] double y(int j) const;
    [[nodiscard]] std::size_t numPoints() const noexcept;
    [[nodiscard]] int index(int i, int j) const;
    [[nodiscard]] bool isValid(int i, int j) const noexcept;
    [[nodiscard]] bool isBoundary(int i, int j) const noexcept;
    // With periodic y-boundaries there are no y-walls: rows 0..ny-2 form the
    // y-ring (row ny-1 is the duplicate of row 0) and only the x-walls are
    // Dirichlet.
    [[nodiscard]] bool periodicY() const noexcept;
    // The y-index of the neighbor of row j by +-1, wrapping across the
    // periodic seam (row 0 with row ny-2); without periodic boundaries this
    // is just j +- 1.
    [[nodiscard]] int neighborY(int j, int offset) const noexcept;

  private:
    GridSpec spec_;
};

}  // namespace neon

