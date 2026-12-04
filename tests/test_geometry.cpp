#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "neon/Grid2D.hpp"
#include "neon/StructureBuilder.hpp"

TEST_CASE("StructureBuilder assigns heterogeneous regions", "[geometry]") {
    neon::GridSpec spec;
    spec.nx = 21;
    spec.ny = 21;
    spec.dx = 0.1;
    spec.dy = 0.1;

    const neon::Grid2D grid(spec);
    const std::vector<neon::StructureSpec> structures = {
        {
            .type = neon::StructureType::Rectangle,
            .name = "rect",
            .center_x = 1.0,
            .center_y = 1.0,
            .size_x = 0.4,
            .size_y = 0.2,
            .radius = 0.0,
            .permittivity = neon::Complex(4.0, 0.0),
        },
        {
            .type = neon::StructureType::Circle,
            .name = "circle",
            .center_x = 0.5,
            .center_y = 1.5,
            .size_x = 0.0,
            .size_y = 0.0,
            .radius = 0.2,
            .permittivity = neon::Complex(6.0, 0.0),
        },
    };

    const neon::MaterialMap materials =
        neon::StructureBuilder::build(grid, neon::Complex(1.0, 0.0), structures);

    REQUIRE(std::real(materials.at(10, 10)) == Catch::Approx(4.0));
    REQUIRE(std::real(materials.at(5, 15)) == Catch::Approx(6.0));
    REQUIRE(std::real(materials.at(0, 0)) == Catch::Approx(1.0));
}

namespace {

neon::StructureSpec rectangle(double cx, double width, double eps) {
    return {.type = neon::StructureType::Rectangle, .name = "r", .center_x = cx, .center_y = 0.5,
            .size_x = width, .size_y = 1.0, .radius = 0.0, .permittivity = neon::Complex(eps, 0.0)};
}

double totalContrast(const neon::Grid2D& grid, const neon::MaterialMap& m, int rows) {
    double total = 0.0;
    for (int j = 0; j < rows; ++j) {
        for (int i = 0; i < grid.nx(); ++i) total += std::real(m.at(i, j)) - 1.0;
    }
    return total * grid.dx() * grid.dy();
}

}  // namespace

TEST_CASE("Arithmetic averaging conserves slab area and stays y-uniform on a periodic grid", "[geometry]") {
    neon::GridSpec spec;
    spec.nx = 81;
    spec.ny = 41;
    spec.dx = spec.dy = 0.025;
    spec.periodic_y = true;
    const neon::Grid2D grid(spec);
    for (const double t : {0.1, 0.2501, 0.2613, 0.3377, 0.5}) {
        const auto m = neon::StructureBuilder::build(
            grid, 1.0, {rectangle(1.0, t, 4.0)}, neon::GeometryAveraging::Arithmetic);
        REQUIRE(totalContrast(grid, m, 40) == Catch::Approx(3.0 * t).epsilon(1e-12));
        for (int j = 1; j < 41; ++j) {
            for (int i = 0; i < 81; ++i) REQUIRE(std::abs(m.at(i, j) - m.at(i, 0)) < 1e-12);
        }
    }
}

TEST_CASE("Arithmetic averaging gives the union, last structure winning, where edges share a cell", "[geometry]") {
    neon::GridSpec spec;
    spec.nx = 81;
    spec.ny = 41;
    spec.dx = spec.dy = 0.025;
    spec.periodic_y = true;
    const neon::Grid2D grid(spec);
    // Abutting at x = 1.005, inside the cell of node 40: [0.9875, 1.0125].
    const auto abut = neon::StructureBuilder::build(
        grid, 1.0, {rectangle(0.905, 0.2, 4.0), rectangle(1.105, 0.2, 2.0)}, neon::GeometryAveraging::Arithmetic);
    REQUIRE(std::real(abut.at(40, 7)) == Catch::Approx(0.7 * 4.0 + 0.3 * 2.0));
    const auto overlap = neon::StructureBuilder::build(
        grid, 1.0, {rectangle(0.9, 0.4, 4.0), rectangle(1.0, 0.2, 2.0)}, neon::GeometryAveraging::Arithmetic);
    REQUIRE(totalContrast(grid, overlap, 40) == Catch::Approx(3.0 * 0.2 + 1.0 * 0.2).epsilon(1e-12));
}

TEST_CASE("Arithmetic averaging resolves circle radius", "[geometry]") {
    neon::GridSpec spec;
    spec.nx = 161;
    spec.ny = 33;
    spec.dx = spec.dy = 0.0125;
    spec.periodic_y = true;
    const neon::Grid2D grid(spec);
    for (const double r : {0.0125, 0.02, 0.0203, 0.05, 0.08}) {
        const neon::StructureSpec c{.type = neon::StructureType::Circle, .name = "c", .center_x = 1.0,
                                    .center_y = 0.2, .size_x = 0.0, .size_y = 0.0, .radius = r,
                                    .permittivity = neon::Complex(3.0, 0.5)};
        const auto m = neon::StructureBuilder::build(grid, 1.0, {c}, neon::GeometryAveraging::Arithmetic);
        REQUIRE(totalContrast(grid, m, 32) == Catch::Approx(2.0 * neon::kPi * r * r).epsilon(2e-3));
    }
}

TEST_CASE("Staircase remains the default geometry mapping", "[geometry]") {
    neon::GridSpec spec;
    spec.nx = 81;
    spec.ny = 41;
    spec.dx = spec.dy = 0.025;
    const neon::Grid2D grid(spec);
    const auto m = neon::StructureBuilder::build(grid, 1.0, {rectangle(1.0, 0.2613, 4.0)});
    for (int j = 0; j < 41; ++j) {
        for (int i = 0; i < 81; ++i) {
            const double e = std::real(m.at(i, j));
            REQUIRE((e == 1.0 || e == 4.0));
        }
    }
}
