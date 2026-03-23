#include <filesystem>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "neon/Config.hpp"

TEST_CASE("Config parser resolves defaults and relative indices", "[config]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "config_parse.json";
    const neon::SimulationConfig config = neon::loadConfig(path);

    REQUIRE(config.simulation.name == "config_parse");
    REQUIRE(config.grid.nx == 41);
    REQUIRE(config.grid.ny == 19);
    REQUIRE(config.source.y_max_index == 17);
    REQUIRE(config.monitors.right_x_index == 39);
    REQUIRE(std::real(config.physics.background_permittivity) == Catch::Approx(1.0));
    REQUIRE(std::imag(config.physics.background_permittivity) == Catch::Approx(0.0));
    REQUIRE(config.structures.size() == 1);
}

TEST_CASE("Config parser supports nested PML settings and VTK output", "[config]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "config_parse_pml.json";
    const neon::SimulationConfig config = neon::loadConfig(path);

    REQUIRE(config.simulation.write_vtk);
    REQUIRE(config.physics.absorbing_layer.enabled);
    REQUIRE(config.physics.absorbing_layer.mode == neon::AbsorberMode::PML);
    REQUIRE(config.physics.absorbing_layer.pml.cells == 10);
    REQUIRE(config.physics.absorbing_layer.pml.max_stretch == Catch::Approx(1.8));
    REQUIRE(config.physics.absorbing_layer.pml.polynomial_order == 3);
    REQUIRE(config.solver.type == neon::SolverType::BiCGSTAB);
    REQUIRE(!config.solver.allow_fallback_to_sparse_lu);
}
