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

  private:
    GridSpec spec_;
};

}  // namespace neon

