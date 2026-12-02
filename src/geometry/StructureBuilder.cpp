#include "neon/StructureBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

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

// Midpoint strips per breakpoint interval where a circle is present.
constexpr int kCircleStrips = 64;

// Integral of the permittivity along y in [y0, y1] at fixed x; exact, last structure wins.
Complex integrateColumn(
    const std::vector<StructureSpec>& structures,
    const Complex background,
    const double x,
    const double y0,
    const double y1
) {
    std::vector<double> cuts{y0, y1};
    std::vector<std::pair<double, double>> spans(structures.size(), {1.0, -1.0});
    for (std::size_t s = 0; s < structures.size(); ++s) {
        const auto& structure = structures[s];
        double half = -1.0;
        if (structure.type == StructureType::Rectangle) {
            if (std::abs(x - structure.center_x) < 0.5 * structure.size_x) {
                half = 0.5 * structure.size_y;
            }
        } else {
            const double dx = x - structure.center_x;
            const double remainder = structure.radius * structure.radius - dx * dx;
            if (structure.radius > 0.0 && remainder > 0.0) {
                half = std::sqrt(remainder);
            }
        }
        if (half <= 0.0) {
            continue;
        }
        spans[s] = {structure.center_y - half, structure.center_y + half};
        for (const double edge : {spans[s].first, spans[s].second}) {
            if (edge > y0 && edge < y1) {
                cuts.push_back(edge);
            }
        }
    }
    std::sort(cuts.begin(), cuts.end());
    Complex total(0.0, 0.0);
    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
        const double middle = 0.5 * (cuts[c] + cuts[c + 1]);
        Complex value = background;
        for (std::size_t s = 0; s < structures.size(); ++s) {
            if (middle > spans[s].first && middle < spans[s].second) {
                value = structures[s].permittivity;
            }
        }
        total += value * (cuts[c + 1] - cuts[c]);
    }
    return total;
}

Complex integrateBox(
    const std::vector<StructureSpec>& structures,
    const Complex background,
    const double x0,
    const double x1,
    const double y0,
    const double y1
) {
    std::vector<double> cuts{x0, x1};
    for (const auto& structure : structures) {
        const double half = structure.type == StructureType::Rectangle ? 0.5 * structure.size_x
                                                                       : structure.radius;
        for (const double edge : {structure.center_x - half, structure.center_x + half}) {
            if (edge > x0 && edge < x1) {
                cuts.push_back(edge);
            }
        }
    }
    std::sort(cuts.begin(), cuts.end());
    Complex total(0.0, 0.0);
    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
        const double width = cuts[c + 1] - cuts[c];
        const double middle = 0.5 * (cuts[c] + cuts[c + 1]);
        const bool curved = std::any_of(structures.begin(), structures.end(), [&](const auto& s) {
            return s.type == StructureType::Circle && std::abs(middle - s.center_x) < s.radius;
        });
        const int strips = curved ? kCircleStrips : 1;
        for (int k = 0; k < strips; ++k) {
            const double x = cuts[c] + width * (k + 0.5) / strips;
            total += integrateColumn(structures, background, x, y0, y1) *
                     (width / static_cast<double>(strips));
        }
    }
    return total;
}

void fillAveraged(
    const Grid2D& grid,
    const Complex background,
    const std::vector<StructureSpec>& structures,
    MaterialMap& materials
) {
    const double x_min = grid.x(0);
    const double x_max = grid.x(grid.nx() - 1);
    const double y_min = grid.y(0);
    const double y_max = grid.y(grid.ny() - 1);
    for (int j = 0; j < grid.ny(); ++j) {
        // Cells are clipped to the domain. With periodic y the seam rows are one
        // node, whose cell is the two half-cells at the bottom and top edges.
        std::vector<std::pair<double, double>> y_ranges;
        if (grid.periodicY() && (j == 0 || j == grid.ny() - 1)) {
            y_ranges = {{y_min, y_min + 0.5 * grid.dy()}, {y_max - 0.5 * grid.dy(), y_max}};
        } else {
            y_ranges = {{std::max(y_min, grid.y(j) - 0.5 * grid.dy()),
                         std::min(y_max, grid.y(j) + 0.5 * grid.dy())}};
        }
        for (int i = 0; i < grid.nx(); ++i) {
            const double x0 = std::max(x_min, grid.x(i) - 0.5 * grid.dx());
            const double x1 = std::min(x_max, grid.x(i) + 0.5 * grid.dx());
            Complex total(0.0, 0.0);
            double area = 0.0;
            for (const auto& [y0, y1] : y_ranges) {
                total += integrateBox(structures, background, x0, x1, y0, y1);
                area += (x1 - x0) * (y1 - y0);
            }
            materials.set(i, j, total / area);
        }
    }
}

}  // namespace

MaterialMap StructureBuilder::build(
    const Grid2D& grid,
    const Complex background_permittivity,
    const std::vector<StructureSpec>& structures,
    const GeometryAveraging averaging
) {
    MaterialMap materials(grid, background_permittivity);
    if (averaging == GeometryAveraging::Arithmetic) {
        fillAveraged(grid, background_permittivity, structures, materials);
        return materials;
    }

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

