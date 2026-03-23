#include <cmath>
#include <filesystem>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "neon/BoundaryCondition.hpp"
#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/HelmholtzAssembler.hpp"
#include "neon/LinearSolver.hpp"
#include "neon/PostProcessor.hpp"
#include "neon/SourceModel.hpp"
#include "neon/StructureBuilder.hpp"
namespace {

neon::PostProcessResult solveCase(const neon::SimulationConfig& config) {
    neon::Grid2D grid(config.grid);
    neon::PhysicsSpec physics = config.physics;
    neon::MaterialMap materials =
        neon::StructureBuilder::build(grid, physics.background_permittivity, config.structures);

    const neon::AbsorbingLayer absorber(physics.absorbing_layer);
    absorber.apply(grid, materials);
    const neon::AbsorberProfile absorber_profile = absorber.buildProfile(grid);

    const auto source = neon::makeSourceModel(config.source);
    const neon::HelmholtzAssembler assembler;
    const neon::LinearSystem system =
        assembler.assemble(grid, materials, absorber_profile, *source, physics);
    const neon::LinearSolver solver(config.solver);
    const neon::VectorXcd field = solver.solve(system).solution;

    const neon::PostProcessor post(grid, physics, config.monitors);
    return post.analyze(field);
}

std::vector<double> unwrapPhases(const std::vector<neon::LineSample>& samples) {
    std::vector<double> unwrapped;
    if (samples.empty()) {
        return unwrapped;
    }

    unwrapped.reserve(samples.size());
    unwrapped.push_back(samples.front().phase);
    for (std::size_t i = 1; i < samples.size(); ++i) {
        double phase = samples[i].phase;
        while (phase - unwrapped.back() > neon::kPi) {
            phase -= 2.0 * neon::kPi;
        }
        while (phase - unwrapped.back() < -neon::kPi) {
            phase += 2.0 * neon::kPi;
        }
        unwrapped.push_back(phase);
    }
    return unwrapped;
}

}  // namespace

TEST_CASE("Homogeneous propagation matches the expected phase advance", "[solver][validation]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "homogeneous_small.json";
    const neon::SimulationConfig config = neon::loadConfig(path);

    const neon::PostProcessResult result = solveCase(config);
    const std::vector<double> phases = unwrapPhases(result.centerline);
    const int i0 = 20;
    const int i1 = 50;
    const double slope =
        (phases.at(static_cast<std::size_t>(i1)) - phases.at(static_cast<std::size_t>(i0))) /
        (result.centerline.at(static_cast<std::size_t>(i1)).position -
         result.centerline.at(static_cast<std::size_t>(i0)).position);
    const double expected_k =
        (2.0 * neon::kPi / config.physics.wavelength) *
        std::real(std::sqrt(config.physics.background_permittivity));

    REQUIRE(result.metrics.max_intensity > 0.0);
    REQUIRE(std::isfinite(result.metrics.max_intensity));
    REQUIRE(result.metrics.total_forward_flux_right > 0.0);
    REQUIRE(result.metrics.total_forward_flux_right > result.metrics.total_backward_flux_right);
    REQUIRE(slope == Catch::Approx(expected_k).margin(1.0));
}

TEST_CASE("Dielectric slab changes the transmission response relative to the reference case", "[solver][regression]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "slab_small.json";
    const neon::SimulationConfig slab_config = neon::loadConfig(path);
    neon::SimulationConfig reference_config = slab_config;
    reference_config.structures.clear();

    const neon::PostProcessResult slab_result = solveCase(slab_config);
    const neon::PostProcessResult reference_result = solveCase(reference_config);

    const double incident_flux = reference_result.metrics.transmission_proxy;
    REQUIRE(incident_flux > 0.0);

    const double numerical_t = slab_result.metrics.transmission_proxy / incident_flux;
    const double numerical_r = slab_result.metrics.reflection_proxy / incident_flux;
    const double benchmark_t = slab_result.metrics.benchmark_normalized_transmission;
    const double benchmark_r = slab_result.metrics.benchmark_normalized_reflection;

    REQUIRE(numerical_r >= 0.0);
    REQUIRE(std::abs(numerical_t - 1.0) > 0.05);
    REQUIRE(slab_result.metrics.max_intensity > reference_result.metrics.max_intensity);
    REQUIRE(benchmark_t >= 0.0);
    REQUIRE(benchmark_t <= 1.0);
    REQUIRE(benchmark_r >= 0.0);
    REQUIRE(benchmark_r <= 1.0);
    REQUIRE(benchmark_t + benchmark_r == Catch::Approx(1.0).margin(1.0e-10));
}

TEST_CASE("Scalar PML reduces homogeneous-domain backscatter relative to the legacy sponge", "[solver][pml]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "homogeneous_small.json";
    const neon::SimulationConfig pml_config = neon::loadConfig(path);
    neon::SimulationConfig sponge_config = pml_config;
    sponge_config.physics.absorbing_layer.mode = neon::AbsorberMode::Sponge;

    const neon::PostProcessResult pml_result = solveCase(pml_config);
    const neon::PostProcessResult sponge_result = solveCase(sponge_config);

    REQUIRE(pml_result.metrics.left_reflection_ratio < sponge_result.metrics.left_reflection_ratio);
    REQUIRE(pml_result.metrics.right_backscatter_ratio < sponge_result.metrics.right_backscatter_ratio);
}
