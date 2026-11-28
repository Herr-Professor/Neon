#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/HelmholtzAssembler.hpp"
#include "neon/LinearSolver.hpp"
#include "neon/PostProcessor.hpp"
#include "neon/SourceModel.hpp"
#include "neon/StructureBuilder.hpp"
#include "neon/Validation.hpp"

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

    const neon::PostProcessor post(grid, physics, config.monitors, config.source.incident_angle_deg);
    return post.analyze(field);
}

neon::VectorXcd syntheticPlaneWave(const neon::SimulationConfig& config, const double wavenumber, const double direction) {
    neon::Grid2D grid(config.grid);
    neon::VectorXcd field(grid.numPoints());
    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            field(grid.index(i, j)) =
                std::exp(neon::Complex(0.0, direction) * wavenumber * grid.x(i));
        }
    }
    return field;
}

double relativeL2(const neon::VectorXcd& numeric, const neon::VectorXcd& analytic) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (Eigen::Index i = 0; i < numeric.size(); ++i) {
        numerator += std::norm(numeric(i) - analytic(i));
        denominator += std::norm(analytic(i));
    }
    return std::sqrt(numerator) / std::sqrt(denominator);
}

// The structure-to-grid mapping quantizes the slab to an integer number of
// cells (both faces inclusive); the numeric solution is the solution of the
// discrete problem with that effective thickness, so the analytic TMM must be
// evaluated on the discretized thickness for an honest comparison.
double discretizedThickness(const neon::SimulationConfig& config, const int structure_index) {
    const neon::Grid2D grid(config.grid);
    const auto& structure = config.structures.at(static_cast<std::size_t>(structure_index));
    const double x_min = structure.center_x - structure.size_x / 2.0;
    const double x_max = structure.center_x + structure.size_x / 2.0;
    int count = 0;
    for (int i = 0; i < grid.nx(); ++i) {
        const double x = grid.x(i);
        if (x >= x_min && x <= x_max) {
            ++count;
        }
    }
    return static_cast<double>(count) * grid.dx();
}

}  // namespace

TEST_CASE("Forward/backward decomposition recovers analytically constructed waves", "[observables][validation]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "homogeneous_small.json";
    const neon::SimulationConfig config = neon::loadConfig(path);
    neon::Grid2D grid(config.grid);
    const double k = (2.0 * neon::kPi / config.physics.wavelength) *
                     std::real(std::sqrt(config.physics.background_permittivity));

    const neon::PostProcessor post(grid, config.physics, config.monitors, 0.0);

    SECTION("Pure forward wave e^{+ikx}") {
        const neon::VectorXcd field = syntheticPlaneWave(config, k, +1.0);
        const neon::PostProcessResult result = post.analyze(field);
        REQUIRE(std::abs(result.metrics.forward_amplitude_right) == Catch::Approx(1.0).margin(1.0e-9));
        REQUIRE(std::abs(result.metrics.forward_amplitude_left) == Catch::Approx(1.0).margin(1.0e-9));
        REQUIRE(std::abs(result.metrics.backward_amplitude_right) < 1.0e-9);
        REQUIRE(std::abs(result.metrics.backward_amplitude_left) < 1.0e-9);
        REQUIRE(result.metrics.total_forward_flux_right > 0.0);
        REQUIRE(result.metrics.total_backward_flux_right < 1.0e-12);
    }

    SECTION("Pure backward wave e^{-ikx}") {
        const neon::VectorXcd field = syntheticPlaneWave(config, k, -1.0);
        const neon::PostProcessResult result = post.analyze(field);
        REQUIRE(std::abs(result.metrics.backward_amplitude_right) == Catch::Approx(1.0).margin(1.0e-9));
        REQUIRE(std::abs(result.metrics.forward_amplitude_right) < 1.0e-9);
        REQUIRE(result.metrics.total_forward_flux_right < 1.0e-12);
        REQUIRE(result.metrics.total_backward_flux_right > 0.0);
    }

    SECTION("Standing wave cos(kx) splits into equal forward and backward parts") {
        neon::VectorXcd field(grid.numPoints());
        for (int j = 0; j < grid.ny(); ++j) {
            for (int i = 0; i < grid.nx(); ++i) {
                field(grid.index(i, j)) = std::cos(k * grid.x(i));
            }
        }
        const neon::PostProcessResult result = post.analyze(field);
        REQUIRE(std::abs(result.metrics.forward_amplitude_right) == Catch::Approx(0.5).margin(1.0e-9));
        REQUIRE(std::abs(result.metrics.backward_amplitude_right) == Catch::Approx(0.5).margin(1.0e-9));
        // Flux: k_eff * |A+/-|^2 integrated over the monitor aperture rows.
        // The discrete derivative eigen-wavenumber is sin(k*dx)/dx; the total
        // flux sums k_eff*|A+|^2 * dy over the monitor's y-range.
        const double k_discrete = std::sin(k * grid.dx()) / grid.dx();
        const int monitor_rows = config.monitors.y_max_index - config.monitors.y_min_index + 1;
        const double expected_flux = k_discrete * 0.25 * static_cast<double>(monitor_rows) * grid.dy();
        REQUIRE(result.metrics.total_forward_flux_right ==
                Catch::Approx(expected_flux).margin(1.0e-9));
    }
}

TEST_CASE("Reference-normalized observables are exact for an empty structure", "[observables][validation]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "homogeneous_small.json";
    const neon::SimulationConfig config = neon::loadConfig(path);

    const neon::PostProcessResult structure_result = solveCase(config);
    neon::SimulationConfig reference_config = config;
    reference_config.structures.clear();
    const neon::PostProcessResult reference_result = solveCase(reference_config);

    neon::PostProcessResult combined = structure_result;
    const neon::Grid2D grid(config.grid);
    const neon::PostProcessor post(grid, config.physics, config.monitors, 0.0);
    post.combineWithReference(combined, reference_result);

    REQUIRE(std::abs(combined.metrics.reference_transmission_coefficient) ==
            Catch::Approx(1.0).margin(1.0e-6));
    REQUIRE(std::abs(combined.metrics.reference_reflection_coefficient) < 1.0e-6);
    REQUIRE(combined.metrics.transmission == Catch::Approx(1.0).margin(1.0e-6));
    REQUIRE(combined.metrics.reflection < 1.0e-6);
    REQUIRE(std::abs(combined.metrics.energy_closure_error) < 1.0e-6);
}

TEST_CASE("Reference-normalized slab observables agree with the analytic TMM result", "[observables][validation]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "slab_fullheight_small.json";
    const neon::SimulationConfig slab_config = neon::loadConfig(path);

    const neon::PostProcessResult slab_result = solveCase(slab_config);
    neon::SimulationConfig reference_config = slab_config;
    reference_config.structures.clear();
    const neon::PostProcessResult reference_result = solveCase(reference_config);

    neon::PostProcessResult combined = slab_result;
    const neon::Grid2D grid(slab_config.grid);
    const neon::PostProcessor post(grid, slab_config.physics, slab_config.monitors, 0.0);
    post.combineWithReference(combined, reference_result);

    const neon::validation::SlabAnalyticResult analytic = neon::validation::slabTransmission(
        slab_config.physics.wavelength,
        neon::Complex(1.0, 0.0),
        std::sqrt(slab_config.structures.at(0).permittivity),
        neon::Complex(1.0, 0.0),
        discretizedThickness(slab_config, 0)
    );

    REQUIRE(combined.metrics.has_reference_observables);
    // Periodic y-boundaries admit the y-uniform plane-wave mode, so the
    // geometry is exactly 1D; the TMM is evaluated on the discretized
    // thickness, so the agreement must be tight.
    REQUIRE(std::abs(combined.metrics.transmission - analytic.transmittance) < 5.0e-3);
    REQUIRE(std::abs(combined.metrics.reflection - analytic.reflectance) < 2.0e-3);
    // Closure must be near zero for the lossless slab.
    REQUIRE(std::abs(combined.metrics.energy_closure_error) < 5.0e-3);
}

// Periodic-y seam regression: with periodic y-boundaries the unique ring rows
// are 0..ny-2 (row ny-1 is the duplicate of row 0), so a full-height line
// source must inject into every ring row including row 0. This guards the
// clamp that previously forced line sources to start at row 1, leaving the
// seam row unsourced and breaking the y-translation invariance of the solved
// field.
TEST_CASE("Periodic-y line source covers the full ring and the solved field is y-uniform", "[observables][validation][periodic]") {
    neon::SimulationConfig config;
    config.grid.nx = 41;
    config.grid.ny = 21;
    config.grid.dx = 0.05;
    config.grid.dy = 0.05;
    config.grid.periodic_y = true;
    config.physics.wavelength = 0.7;
    config.physics.background_permittivity = neon::Complex(1.0, 0.0);
    config.physics.absorbing_layer.enabled = true;
    config.physics.absorbing_layer.mode = neon::AbsorberMode::PML;
    config.physics.absorbing_layer.pml.cells = 8;
    config.physics.absorbing_layer.pml.max_stretch = 2.0;
    config.physics.absorbing_layer.pml.polynomial_order = 2;
    config.source.type = neon::SourceType::PlaneWaveLine;
    config.source.amplitude = neon::Complex(1.0, 0.0);
    config.source.x_index = 10;
    config.source.y_min_index = 0;
    config.source.y_max_index = config.grid.ny - 2;
    config.source.incident_angle_deg = 0.0;
    config.source.phase_origin_x = 0.0;
    config.source.phase_origin_y = 0.5;
    config.monitors.enabled = false;
    config.solver.type = neon::SolverType::SparseLU;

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

    // (a) The source must inject the identical rhs value into every unique
    // ring row (theta = 0 removes the y-phase dependence), including row 0,
    // and must leave the duplicate row ny-1 untouched.
    const neon::Complex expected =
        config.source.amplitude *
        std::exp(neon::Complex(0.0, 1.0) *
                 (2.0 * neon::kPi / config.physics.wavelength) * grid.x(config.source.x_index));
    for (int j = 0; j <= config.grid.ny - 2; ++j) {
        const neon::Complex value = system.rhs(grid.index(config.source.x_index, j));
        REQUIRE(std::abs(value - expected) < 1.0e-12);
    }
    REQUIRE(std::abs(system.rhs(grid.index(config.source.x_index, config.grid.ny - 1))) < 1.0e-15);

    // (b) The solved field must be y-uniform on the ring away from the source
    // column and the x-PML (uniform background plus theta = 0 leaves the
    // discrete problem translation-invariant in y; before the clamp fix the
    // unsourced seam row broke this by O(amplitude)).
    const neon::LinearSolver solver(config.solver);
    const neon::VectorXcd field = solver.solve(system).solution;
    for (int i = 2; i < config.grid.nx - 2; ++i) {
        if (i == config.source.x_index) {
            continue;
        }
        double min_mag = std::numeric_limits<double>::infinity();
        double max_mag = 0.0;
        double sum_mag = 0.0;
        for (int j = 0; j <= config.grid.ny - 2; ++j) {
            const double mag = std::abs(field(grid.index(i, j)));
            if (mag < min_mag) {
                min_mag = mag;
            }
            if (mag > max_mag) {
                max_mag = mag;
            }
            sum_mag += mag;
        }
        const double mean = sum_mag / static_cast<double>(config.grid.ny - 1);
        REQUIRE(mean > 0.0);
        REQUIRE((max_mag - min_mag) / mean < 1.0e-6);
    }
}

namespace {

struct ManufacturedRun {
    double rel_l2{0.0};
    double rel_residual{0.0};
};

// Solves the manufactured Helmholtz problem at the given config and measures
// the relative L2 error of the numeric field against the analytic
// sin(pi*mx*x'/Lx) sin(pi*my*y'/Ly) field, plus the relative residual of the
// discrete system (sanity that the LU solve is exact to roundoff).
ManufacturedRun runManufactured(neon::SimulationConfig config, const int mx, const int my) {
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
    const neon::SolverResult result = solver.solve(system);
    const neon::VectorXcd& numeric = result.solution;

    const double lx = static_cast<double>(config.grid.nx - 1) * config.grid.dx;
    const double ly = static_cast<double>(config.grid.ny - 1) * config.grid.dy;
    const double a = neon::kPi * static_cast<double>(mx) / lx;
    const double b = neon::kPi * static_cast<double>(my) / ly;
    neon::VectorXcd analytic(grid.numPoints());
    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            analytic(grid.index(i, j)) =
                std::sin(a * (grid.x(i) - grid.originX())) *
                std::sin(b * (grid.y(j) - grid.originY()));
        }
    }

    ManufacturedRun run;
    run.rel_l2 = relativeL2(numeric, analytic);
    const neon::VectorXcd residual = system.matrix * numeric - system.rhs;
    run.rel_residual = residual.norm() / system.rhs.norm();
    return run;
}

}  // namespace

// Manufactured-solution operator verification: the exact Helmholtz residual
// (nabla^2 + k0^2 eps) sin(pi*mx*x'/Lx) sin(pi*my*y'/Ly) is injected and the
// numeric field must converge to the analytic field at the expected second
// order of the 5-point stencil (the truncation error of the standard
// Laplacian contains only pure fourth derivatives, so p -> 2 cleanly for the
// sin-sin field). Four resolutions (dx = 0.05, 0.025, 0.0125, 0.00625) span
// the cases: real permittivity, complex permittivity, a field with more
// x/y structure (mode 2,2), and the periodic-y wrap (mode (1,2) is even in y,
// so the manufactured field is consistent with the seam).
TEST_CASE("Manufactured solution converges at second order under grid refinement", "[solver][validation]") {
    struct GridSpec {
        int nx;
        int ny;
        double dx;
        double dy;
    };
    const std::vector<GridSpec> grids = {
        {41, 21, 0.05, 0.05},
        {81, 41, 0.025, 0.025},
        {161, 81, 0.0125, 0.0125},
        {321, 161, 0.00625, 0.00625},
    };
    struct CaseSpec {
        const char* name;
        neon::Complex eps;
        int mx;
        int my;
        bool periodic_y;
    };
    const std::vector<CaseSpec> cases = {
        {"real eps, mode (1,1), Dirichlet", {1.0, 0.0}, 1, 1, false},
        {"complex eps 1.5-0.3i, mode (1,1), Dirichlet", {1.5, -0.3}, 1, 1, false},
        {"real eps, mode (2,2), Dirichlet", {1.0, 0.0}, 2, 2, false},
        {"real eps, mode (1,2), periodic-y", {1.0, 0.0}, 1, 2, true},
    };

    for (const auto& case_spec : cases) {
        std::vector<ManufacturedRun> runs;
        for (const auto& grid_spec : grids) {
            neon::SimulationConfig config;
            config.grid.nx = grid_spec.nx;
            config.grid.ny = grid_spec.ny;
            config.grid.dx = grid_spec.dx;
            config.grid.dy = grid_spec.dy;
            config.grid.periodic_y = case_spec.periodic_y;
            config.physics.wavelength = 0.7;
            config.physics.background_permittivity = case_spec.eps;
            config.physics.absorbing_layer.enabled = false;
            config.physics.absorbing_layer.mode = neon::AbsorberMode::None;
            config.source.type = neon::SourceType::Manufactured;
            config.source.amplitude = neon::Complex(1.0, 0.0);
            config.source.manufactured_mode_x = case_spec.mx;
            config.source.manufactured_mode_y = case_spec.my;
            config.monitors.enabled = false;
            config.solver.type = neon::SolverType::SparseLU;
            runs.push_back(runManufactured(config, case_spec.mx, case_spec.my));
        }

        std::ostringstream table;
        table << "case: " << case_spec.name << "\n";
        table << "  dx       rel L2 error   rel residual   order p\n";
        for (std::size_t i = 0; i < grids.size(); ++i) {
            table << "  " << std::setw(6) << grids[i].dx << "   " << std::setw(13)
                  << runs[i].rel_l2 << "   " << std::setw(13) << runs[i].rel_residual;
            if (i > 0) {
                const double p = std::log(runs[i - 1].rel_l2 / runs[i].rel_l2) / std::log(2.0);
                table << "   " << std::setw(9) << p;
            }
            table << "\n";
        }
        INFO(table.str());

        for (std::size_t i = 1; i < runs.size(); ++i) {
            REQUIRE(runs[i].rel_l2 < runs[i - 1].rel_l2);
        }
        // The 5-point stencil is second-order, so the observed order on the
        // finest interval must sit close to 2.
        const double p = std::log(runs[2].rel_l2 / runs[3].rel_l2) / std::log(2.0);
        REQUIRE(p > 1.7);
        REQUIRE(p < 2.3);
        // The direct LU solve must be exact to roundoff at every resolution.
        for (std::size_t i = 0; i < runs.size(); ++i) {
            REQUIRE(runs[i].rel_residual < 1.0e-10);
        }
    }
}
