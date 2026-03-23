#include "neon/StructureBuilder.hpp"

#include <cmath>

namespace neon {
namespace {

bool insideRectangle(const StructureSpec& structure, const double x, const double y) {
    const double half_x = 0.5 * structure.size_x;
    const double half_y = 0.5 * structure.size_y;
    return std::abs(x - structure.center_x) <= half_x && std::abs(y - structure.center_y) <= half_y;
}

bool insideCircle(const StructureSpec& structure, const double x, const double y) {
    const double dx = x - structure.center_x;
    const double dy = y - structure.center_y;
    return dx * dx + dy * dy <= structure.radius * structure.radius;
}

}  // namespace

MaterialMap StructureBuilder::build(
    const Grid2D& grid,
    const Complex background_permittivity,
    const std::vector<StructureSpec>& structures
) {
    MaterialMap materials(grid, background_permittivity);

    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const double x = grid.x(i);
            const double y = grid.y(j);

            for (const auto& structure : structures) {
                const bool inside = structure.type == StructureType::Rectangle
                                        ? insideRectangle(structure, x, y)
                                        : insideCircle(structure, x, y);
                if (inside) {
                    materials.set(i, j, structure.permittivity);
                }
            }
        }
    }

    return materials;
}

}  // namespace neon

