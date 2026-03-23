#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "neon/BoundaryCondition.hpp"
#include "neon/Grid2D.hpp"
#include "neon/MaterialMap.hpp"

TEST_CASE("Scalar PML profile is complex near the edge and identity in the interior", "[boundary]") {
    neon::GridSpec spec;
    spec.nx = 41;
    spec.ny = 21;
    spec.dx = 0.02;
    spec.dy = 0.02;

    const neon::Grid2D grid(spec);
    neon::AbsorbingLayerConfig absorber_config;
    absorber_config.enabled = true;
    absorber_config.mode = neon::AbsorberMode::PML;
    absorber_config.pml.cells = 6;
    absorber_config.pml.max_stretch = 2.0;
    absorber_config.pml.polynomial_order = 2;

    const neon::AbsorbingLayer absorber(absorber_config);
    const neon::AbsorberProfile profile = absorber.buildProfile(grid);

    REQUIRE(profile.usesPml());
    REQUIRE(std::imag(profile.sx_center.front()) > 0.0);
    REQUIRE(std::imag(profile.sy_center.front()) > 0.0);
    REQUIRE(std::imag(profile.sx_center.at(static_cast<std::size_t>(grid.nx() / 2))) == Catch::Approx(0.0));
    REQUIRE(std::imag(profile.sy_center.at(static_cast<std::size_t>(grid.ny() / 2))) == Catch::Approx(0.0));
}

TEST_CASE("Legacy sponge absorber still modifies the material map", "[boundary]") {
    neon::GridSpec spec;
    spec.nx = 21;
    spec.ny = 21;
    spec.dx = 0.02;
    spec.dy = 0.02;

    const neon::Grid2D grid(spec);
    neon::MaterialMap materials(grid, neon::Complex(1.0, 0.0));
    neon::AbsorbingLayerConfig absorber_config;
    absorber_config.enabled = true;
    absorber_config.mode = neon::AbsorberMode::Sponge;
    absorber_config.sponge.cells = 4;
    absorber_config.sponge.strength = 3.0;
    absorber_config.sponge.polynomial_order = 2;

    const neon::AbsorbingLayer absorber(absorber_config);
    absorber.apply(grid, materials);
    const neon::AbsorberProfile profile = absorber.buildProfile(grid);

    REQUIRE(!profile.usesPml());
    REQUIRE(std::imag(materials.at(0, 0)) > 0.0);
    REQUIRE(std::imag(materials.at(grid.nx() / 2, grid.ny() / 2)) == Catch::Approx(0.0));
}
