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
