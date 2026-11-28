#include "neon/Grid2D.hpp"

#include <stdexcept>

namespace neon {

Grid2D::Grid2D(const GridSpec& spec) : spec_(spec) {
    if (spec_.nx < 3 || spec_.ny < 3) {
        throw std::runtime_error("Grid dimensions must both be at least 3.");
    }
    if (spec_.dx <= 0.0 || spec_.dy <= 0.0) {
        throw std::runtime_error("Grid spacing must be positive.");
    }
}

int Grid2D::nx() const noexcept { return spec_.nx; }
int Grid2D::ny() const noexcept { return spec_.ny; }
double Grid2D::dx() const noexcept { return spec_.dx; }
double Grid2D::dy() const noexcept { return spec_.dy; }
double Grid2D::originX() const noexcept { return spec_.origin_x; }
double Grid2D::originY() const noexcept { return spec_.origin_y; }

double Grid2D::x(const int i) const { return spec_.origin_x + static_cast<double>(i) * spec_.dx; }
double Grid2D::y(const int j) const { return spec_.origin_y + static_cast<double>(j) * spec_.dy; }

std::size_t Grid2D::numPoints() const noexcept {
    return static_cast<std::size_t>(spec_.nx) * static_cast<std::size_t>(spec_.ny);
}

int Grid2D::index(const int i, const int j) const {
    if (!isValid(i, j)) {
        throw std::runtime_error("Grid index out of bounds.");
    }
    return j * spec_.nx + i;
}

bool Grid2D::isValid(const int i, const int j) const noexcept {
    return i >= 0 && i < spec_.nx && j >= 0 && j < spec_.ny;
}

bool Grid2D::isBoundary(const int i, const int j) const noexcept {
    if (spec_.periodic_y) {
        return i == 0 || i == spec_.nx - 1;
    }
    return i == 0 || j == 0 || i == spec_.nx - 1 || j == spec_.ny - 1;
}

bool Grid2D::periodicY() const noexcept { return spec_.periodic_y; }

// The y-index of the neighbor of row j in direction +1 or -1, given the
// neighbor offset. The periodic y-ring consists of rows 0..ny-2 (row ny-1 is
// the duplicate of row 0, handled by the assembler), so the seam couples row
// 0 with row ny-2.
int Grid2D::neighborY(const int j, const int offset) const noexcept {
    if (spec_.periodic_y) {
        if (j == 0 && offset == -1) {
            return spec_.ny - 2;
        }
        if (j == spec_.ny - 2 && offset == 1) {
            return 0;
        }
    }
    return j + offset;
}

}  // namespace neon

