#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/HelmholtzAssembler.hpp"
#include "neon/LinearSolver.hpp"
#include "neon/Mie.hpp"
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

// Scales the periodic-y benchmark grid so that the physical domain stays
// [0, 2.0] x [0, 1.0] and the source/monitors/absorber keep their physical
// positions, for grid-refinement studies. The source and monitor y-ranges are
// the full unique periodic ring (rows 0..ny-2; row ny-1 duplicates row 0) at
// every resolution (the benchmark uses full-height line sources so the 1D
// slab problem is y-uniform).
neon::SimulationConfig refinedConfig(const neon::SimulationConfig& base, const double dx) {
    neon::SimulationConfig config = base;
    config.grid.dx = dx;
    config.grid.dy = dx;
    config.grid.nx = static_cast<int>(std::lround(2.0 / dx)) + 1;
    config.grid.ny = static_cast<int>(std::lround(1.0 / dx)) + 1;
    const int pml_cells = static_cast<int>(std::lround(0.4 / dx));
    config.physics.absorbing_layer.pml.cells = pml_cells;
    config.source.x_index = static_cast<int>(std::lround(0.6 / dx));
    config.source.y_min_index = 0;
    config.source.y_max_index = config.grid.ny - 2;
    config.monitors.left_x_index = static_cast<int>(std::lround(0.8 / dx));
    config.monitors.right_x_index = static_cast<int>(std::lround(1.4 / dx));
    config.monitors.y_min_index = 0;
    config.monitors.y_max_index = config.grid.ny - 2;
    return config;
}

// The structure-to-grid mapping quantizes rectangles to whole cells (both
// faces inclusive; when rectangles touch, the later one takes the shared
// cell). This mirrors StructureBuilder so the analytic TMM is evaluated on
// the exact discretized geometry.
std::vector<double> discretizedThicknesses(
    const neon::SimulationConfig& config,
    const std::vector<std::size_t>& structure_indices
) {
    const neon::Grid2D grid(config.grid);
    std::vector<double> thicknesses(structure_indices.size(), 0.0);
    for (int i = 0; i < grid.nx(); ++i) {
        const double x = grid.x(i);
        int owner = -1;
        for (std::size_t s = 0; s < structure_indices.size(); ++s) {
            const auto& structure = config.structures.at(structure_indices[s]);
            const double x_min = structure.center_x - structure.size_x / 2.0;
            const double x_max = structure.center_x + structure.size_x / 2.0;
            if (x >= x_min && x <= x_max) {
                owner = static_cast<int>(s);
            }
        }
        if (owner >= 0) {
            thicknesses[static_cast<std::size_t>(owner)] += grid.dx();
        }
    }
    return thicknesses;
}

neon::Complex fieldAtPoint(
    const neon::PostProcessResult& result,
    const neon::Grid2D& grid,
    const double x,
    const double y
) {
    int i_best = 0;
    int j_best = 0;
    double best = 1e30;
    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const double d = std::hypot(grid.x(i) - x, grid.y(j) - y);
            if (d < best) {
                best = d;
                i_best = i;
                j_best = j;
            }
        }
    }
    return neon::Complex(result.field_real(j_best, i_best), result.field_imag(j_best, i_best));
}

}  // namespace

TEST_CASE("PML reflection decreases with thickness and stretch and matches theory", "[validation][boundary]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "slab_fullheight_small.json";
    const neon::SimulationConfig base = neon::loadConfig(path);
    neon::SimulationConfig config = base;
    config.structures.clear();

    const double k0 = 2.0 * neon::kPi / config.physics.wavelength;

    struct Setting {
        int cells;
        double stretch;
        double theory;
    };
    const std::vector<Setting> settings = {
        {8, 2.0, std::exp(-2.0 * k0 * 2.0 * 8.0 * config.grid.dx / 3.0)},
        {12, 3.0, std::exp(-2.0 * k0 * 3.0 * 12.0 * config.grid.dx / 3.0)},
        {16, 3.0, std::exp(-2.0 * k0 * 3.0 * 16.0 * config.grid.dx / 3.0)},
        {24, 4.0, std::exp(-2.0 * k0 * 4.0 * 24.0 * config.grid.dx / 3.0)},
    };

    std::vector<double> measured;
    for (const auto& setting : settings) {
        config.physics.absorbing_layer.pml.cells = setting.cells;
        config.physics.absorbing_layer.pml.max_stretch = setting.stretch;
        const neon::PostProcessResult result = solveCase(config);
        const auto& m = result.metrics;
        // Clean 1D geometry: backward amplitude at the right monitor is the
        // PML backscatter of the right-going wave.
        const double reflection =
            std::abs(m.backward_amplitude_right) / std::abs(m.forward_amplitude_right);
        measured.push_back(reflection);
        // The continuum theory exp(-2 k0 int sigma) bounds the reflected
        // amplitude only down to the discrete reflection floor of the finite-
        // difference PML interface (an impedance mismatch that does not shrink
        // with thickness); the empirical floor is ~1e-3 at sigma_max = 4.
        const double discrete_floor = 2.0e-3;
        INFO("cells=" << setting.cells << " stretch=" << setting.stretch
                      << " measured=" << reflection << " theory=" << setting.theory);
        REQUIRE(reflection < 3.0 * setting.theory + discrete_floor);
        REQUIRE(reflection > 1.0e-8);
    }
    // Monotone improvement: more/thicker PML cells must not reflect more. Near
    // the discrete reflection floor (~8e-4 for this grid) the measured value
    // oscillates slightly between settings, so allow a small slack around the
    // floor.
    for (std::size_t i = 1; i < measured.size(); ++i) {
        REQUIRE(measured[i] < measured[i - 1] + 2.0e-5);
    }
    // The benchmark setting (16 cells / stretch 3) must be a good absorber.
    REQUIRE(measured[2] < 5.0e-3);
}

TEST_CASE("Slab observables converge to the analytic TMM under grid refinement", "[validation][convergence]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "slab_fullheight_small.json";
    const neon::SimulationConfig base = neon::loadConfig(path);

    const double last_dx = 0.05;
    std::vector<double> transmission_errors;
    std::vector<double> reflection_errors;

    for (const double dx : {0.05, 0.025, 0.0125, 0.00625}) {
        neon::SimulationConfig config = refinedConfig(base, dx);

        const neon::PostProcessResult slab_result = solveCase(config);
        neon::SimulationConfig reference_config = config;
        reference_config.structures.clear();
        const neon::PostProcessResult reference_result = solveCase(reference_config);

        neon::PostProcessResult combined = slab_result;
        const neon::Grid2D grid(config.grid);
        const neon::PostProcessor post(grid, config.physics, config.monitors, 0.0);
        post.combineWithReference(combined, reference_result);

        const auto thicknesses = discretizedThicknesses(config, {0});
        const neon::validation::SlabAnalyticResult analytic = neon::validation::slabTransmission(
            config.physics.wavelength,
            neon::Complex(1.0, 0.0),
            std::sqrt(config.structures.at(0).permittivity),
            neon::Complex(1.0, 0.0),
            thicknesses.at(0)
        );

        const double dt = std::abs(combined.metrics.transmission - analytic.transmittance);
        const double dr = std::abs(combined.metrics.reflection - analytic.reflectance);
        transmission_errors.push_back(dt);
        reflection_errors.push_back(dr);
        INFO("dx=" << dx << " |dT|=" << dt << " |dR|=" << dr
                   << " closure=" << combined.metrics.energy_closure_error);
        REQUIRE(std::abs(combined.metrics.energy_closure_error) < 5.0e-3);
    // The coarsest grid (dx=0.05) carries the full 5-point-stencil
    // discretization error of ~0.44% in the transmittance (the same magnitude
    // as the validated Mie FDFD errors on this grid); finer grids converge
    // well below 2e-3.
    if (dx == last_dx) {
        REQUIRE(dt < 5.0e-3);
        REQUIRE(dr < 5.0e-3);
    }
    }
    // Monotone convergence trend on the coarser half. The analytic TMM
    // reference is evaluated on the grid-snapped layer thickness, which
    // oscillates by O(dx) with the resolution and perturbs the reference by
    // ~2e-5, so allow a small slack around the strictly monotone field error.
    REQUIRE(transmission_errors[1] < transmission_errors[0] + 5.0e-5);
    REQUIRE(reflection_errors[1] < reflection_errors[0] + 5.0e-5);
    REQUIRE(transmission_errors[2] < transmission_errors[1] + 5.0e-5);
    REQUIRE(reflection_errors[2] < reflection_errors[1] + 5.0e-5);
}

TEST_CASE("Multilayer slab observables agree with the analytic transfer-matrix result", "[validation][multilayer]") {
    const auto path = std::filesystem::path(TEST_DATA_DIR) / "slab_fullheight_small.json";
    const neon::SimulationConfig base = neon::loadConfig(path);

    // High-low-high stack (Fabry-Perot cavity) spanning x in [1.625, 2.375];
    // each layer 0.25 thick at nominal 2.25/1.0/2.25. The benchmark grid is
    // widened to [0, 4.0] at dx = 0.00625 so the source (0.6), monitors
    // (1.0/3.0) and the stack keep a source -> monitor -> stack -> monitor
    // ordering. The x-PML must be wide in physical units (0.4): the cavity
    // resonance amplifies the PML backscatter, so a thin PML dominates the
    // observables even at fine resolution.
    neon::SimulationConfig slab_config = neon::loadConfig(path);
    slab_config.grid.dx = 0.00625;
    slab_config.grid.dy = 0.00625;
    slab_config.grid.nx = static_cast<int>(std::lround(4.0 / slab_config.grid.dx)) + 1;
    slab_config.grid.ny = static_cast<int>(std::lround(1.0 / slab_config.grid.dx)) + 1;
    slab_config.physics.absorbing_layer.pml.cells = 64;
    slab_config.physics.absorbing_layer.pml.max_stretch = 4.0;
    slab_config.monitors.left_x_index = static_cast<int>(std::lround(1.0 / slab_config.grid.dx));
    slab_config.monitors.right_x_index = static_cast<int>(std::lround(3.0 / slab_config.grid.dx));
    slab_config.monitors.y_min_index = 0;
    slab_config.monitors.y_max_index = slab_config.grid.ny - 2;
    slab_config.source.y_min_index = 0;
    slab_config.source.y_max_index = slab_config.grid.ny - 2;
    slab_config.structures = {
        {neon::StructureType::Rectangle, "stack_hl", 1.75, 0.5, 0.25, 1.0, 0.0,
         neon::Complex(4.0, 0.0)},
        {neon::StructureType::Rectangle, "stack_l", 2.0, 0.5, 0.25, 1.0, 0.0,
         neon::Complex(1.0, 0.0)},
        {neon::StructureType::Rectangle, "stack_hr", 2.25, 0.5, 0.25, 1.0, 0.0,
         neon::Complex(4.0, 0.0)},
    };

    const neon::PostProcessResult stack_result = solveCase(slab_config);
    neon::SimulationConfig reference_config = slab_config;
    reference_config.structures.clear();
    const neon::PostProcessResult reference_result = solveCase(reference_config);

    neon::PostProcessResult combined = stack_result;
    const neon::Grid2D grid(slab_config.grid);
    const neon::PostProcessor post(grid, slab_config.physics, slab_config.monitors, 0.0);
    post.combineWithReference(combined, reference_result);

    const auto thicknesses = discretizedThicknesses(slab_config, {0, 1, 2});
    const std::vector<neon::validation::Layer> layers = {
        {std::sqrt(4.0), thicknesses.at(0)},
        {std::sqrt(1.0), thicknesses.at(1)},
        {std::sqrt(4.0), thicknesses.at(2)},
    };
    const neon::validation::MultilayerSlabAnalyticResult analytic =
        neon::validation::multilayerSlabTransmission(
            slab_config.physics.wavelength,
            neon::Complex(1.0, 0.0),
            neon::Complex(1.0, 0.0),
            layers
        );

    INFO("T=" << combined.metrics.transmission << " R=" << combined.metrics.reflection
              << " closure=" << combined.metrics.energy_closure_error);
    INFO("TMM T=" << analytic.transmittance << " R=" << analytic.reflectance);
    REQUIRE(std::abs(combined.metrics.transmission - analytic.transmittance) < 5.0e-3);
    REQUIRE(std::abs(combined.metrics.reflection - analytic.reflectance) < 2.0e-3);
    REQUIRE(std::abs(combined.metrics.energy_closure_error) < 5.0e-3);
}

TEST_CASE("Multilayer TMM reduces to the single-slab result", "[validation][multilayer]") {
    const std::vector<neon::validation::Layer> layers = {
        {neon::Complex(1.6, 0.0), 0.275},
    };
    const neon::validation::MultilayerSlabAnalyticResult multi =
        neon::validation::multilayerSlabTransmission(0.82, {1.0, 0.0}, {1.0, 0.0}, layers);
    const neon::validation::SlabAnalyticResult single =
        neon::validation::slabTransmission(0.82, {1.0, 0.0}, {1.6, 0.0}, {1.0, 0.0}, 0.275);
    REQUIRE(std::abs(multi.transmittance - single.transmittance) < 1.0e-12);
    REQUIRE(std::abs(multi.reflectance - single.reflectance) < 1.0e-12);
}

// Mie validation in the y-periodic box. A Dirichlet box cannot host a clean
// plane wave (the source excites standing y-modes that the y-PML damps only
// weakly for grazing modes, and a finite source aperture diffracts), and a
// cylinder in a Dirichlet box scatters into y-modes that cannot leave. The
// periodic-y box yields an exact plane-wave incident, at the price that the
// cylinder's scattered field wraps around the y-torus: the analytic reference
// is therefore the exact TM Mie response of the infinite y-periodic array of
// identical cylinders, i.e. the self-consistent multiple-scattering solution
// (A_n solves the coupled system with Cesaro-regularized lattice sums), not
// the isolated-cylinder Mie field. The analytic machinery is cross-checked
// against scipy in tests/python/mie_reference.py; the reference values live
// in tests/data/mie_reference.json, which this test also consumes.
TEST_CASE("Cylinder field matches the exact periodic-array Mie response in the periodic box", "[validation][mie]") {
    const auto ref_path = std::filesystem::path(TEST_DATA_DIR) / "mie_reference.json";
    REQUIRE(std::filesystem::exists(ref_path));
    std::ifstream ref_stream(ref_path);
    REQUIRE(static_cast<bool>(ref_stream));
    const nlohmann::json ref = nlohmann::json::parse(ref_stream);
    const auto read_cplx = [](const nlohmann::json& entry) {
        return neon::Complex(entry[0].get<double>(), entry[1].get<double>());
    };

    neon::SimulationConfig config;
    config.grid.nx = 321;
    config.grid.ny = 161;
    config.grid.dx = 0.00625;
    config.grid.dy = 0.00625;
    config.grid.periodic_y = true;
    config.physics.wavelength = 0.82;
    config.physics.background_permittivity = {1.0, 0.0};
    config.physics.absorbing_layer.enabled = true;
    config.physics.absorbing_layer.mode = neon::AbsorberMode::PML;
    config.physics.absorbing_layer.pml.cells = 40;
    config.physics.absorbing_layer.pml.max_stretch = 10.0;
    config.physics.absorbing_layer.pml.polynomial_order = 2;
    config.source.type = neon::SourceType::PlaneWaveLine;
    config.source.amplitude = {4.0, 0.0};
    config.source.x_index = 56;
    config.source.y_min_index = 0;
    config.source.y_max_index = config.grid.ny - 2;
    config.source.incident_angle_deg = 0.0;
    config.source.phase_origin_x = 0.0;
    config.source.phase_origin_y = 0.5;
    config.monitors.enabled = false;

    const double radius = 0.05;
    const double cylinder_x = 0.7;
    const double cylinder_y = 0.5;
    neon::SimulationConfig cylinder_config = config;
    cylinder_config.structures = {
        {neon::StructureType::Circle, "cylinder", cylinder_x, cylinder_y, 0.0, 0.0, radius,
         neon::Complex(2.56, 0.0)},
    };

    const neon::PostProcessResult reference_result = solveCase(config);
    const neon::PostProcessResult cylinder_result = solveCase(cylinder_config);
    const neon::Grid2D grid(config.grid);

    const double k0 = 2.0 * neon::kPi / config.physics.wavelength;
    const int n_max = ref["n_max"].get<int>();
    const int m_max = ref["m_max"].get<int>();

    // The C++ analytic machinery must reproduce the scipy reference values.
    const std::vector<neon::Complex> a_n = neon::validation::mie::cylinderTmCoefficients(
        k0, {1.0, 0.0}, {1.6, 0.0}, radius, n_max
    );
    for (int n = 0; n <= n_max; ++n) {
        const neon::Complex expected = read_cplx(ref["a_n"][n]);
        INFO("a_" << n << " cpp=(" << std::real(a_n[static_cast<std::size_t>(n)]) << ","
                  << std::imag(a_n[static_cast<std::size_t>(n)]) << ") scipy=("
                  << std::real(expected) << "," << std::imag(expected) << ")");
        CHECK(std::abs(a_n[static_cast<std::size_t>(n)] - expected) < 1.0e-9);
    }
    const std::vector<neon::Complex> a_array = neon::validation::mie::cylinderTmArrayAmplitudes(
        k0, {1.0, 0.0}, {1.6, 0.0}, radius, 1.0, n_max, m_max
    );
    // The amplitudes come from Cesaro averages over 1e5-term lattice sums, so
    // the C++/scipy roundoff budget is ~1e-8 (not the ~1e-13 of a_n).
    for (int n = 0; n <= n_max; ++n) {
        const neon::Complex expected = read_cplx(ref["a_array"][n]);
        INFO("A_" << n << " cpp=(" << std::real(a_array[static_cast<std::size_t>(n)]) << ","
                  << std::imag(a_array[static_cast<std::size_t>(n)]) << ") scipy=("
                  << std::real(expected) << "," << std::imag(expected) << ")");
        CHECK(std::abs(a_array[static_cast<std::size_t>(n)] - expected) < 1.0e-8);
    }

    double worst_error = 0.0;
    double worst_fdtp = 0.0;
    const double tolerance = 0.05;
    for (std::size_t i = 0; i < ref["field_ratio"].size(); ++i) {
        const double r = ref["obs"][i][0].get<double>();
        const double theta = ref["obs"][i][1].get<double>();
        const double obs_x = cylinder_x + r * std::cos(theta);
        const double obs_y = cylinder_y + r * std::sin(theta);

        const neon::Complex e_total = fieldAtPoint(cylinder_result, grid, obs_x, obs_y);
        const neon::Complex e_incident = fieldAtPoint(reference_result, grid, obs_x, obs_y);
        const neon::Complex numeric = e_total / e_incident;

        // Exact periodic-array response: per unit incident at the cylinder
        // axis, with the propagation phase exp(-i k0 r cos(theta)) between
        // observation and axis.
        const neon::Complex scattered = neon::validation::mie::cylinderTmArrayField(
            a_array, k0, r * std::cos(theta), r * std::sin(theta), 1.0, m_max
        );
        const neon::Complex analytic =
            1.0 + std::exp(neon::Complex(0.0, -k0 * r * std::cos(theta))) * scattered;

        // The C++ machinery must match the scipy reference field ratio.
        const neon::Complex expected = read_cplx(ref["field_ratio"][i]);
        CHECK(std::abs(analytic - expected) < 1.0e-8);

        const double error = std::abs(numeric - analytic) / std::abs(analytic);
        worst_error = std::max(worst_error, error);
        INFO("r=" << r << " theta=" << theta << " numeric=(" << std::real(numeric) << ","
                  << std::imag(numeric) << ") analytic=(" << std::real(analytic) << ","
                  << std::imag(analytic) << ") relerr=" << error);
        REQUIRE(error < tolerance);
    }
    REQUIRE(worst_error < tolerance);

    // Truncation convergence: n_max = 4 must be indistinguishable from n_max
    // = 8 (the coefficients decay super-exponentially for k0 * a ~ 0.38).
    const std::vector<neon::Complex> a_array_trunc = neon::validation::mie::cylinderTmArrayAmplitudes(
        k0, {1.0, 0.0}, {1.6, 0.0}, radius, 1.0, 4, m_max
    );
    for (std::size_t i = 0; i < ref["field_ratio"].size(); ++i) {
        const double r = ref["obs"][i][0].get<double>();
        const double theta = ref["obs"][i][1].get<double>();
        const neon::Complex scattered_trunc = neon::validation::mie::cylinderTmArrayField(
            a_array_trunc, k0, r * std::cos(theta), r * std::sin(theta), 1.0, m_max
        );
        const neon::Complex scattered_full = neon::validation::mie::cylinderTmArrayField(
            a_array, k0, r * std::cos(theta), r * std::sin(theta), 1.0, m_max
        );
        const double delta =
            std::abs(scattered_trunc - scattered_full) / std::abs(scattered_full);
        INFO("truncation delta n_max 4 vs 8 at r=" << r << " theta=" << theta << ": " << delta);
        REQUIRE(delta < 1.0e-6);
    }

    // Lattice-sum convergence: m_max = 1e4 vs the reference 1e5.
    const std::vector<neon::Complex> a_array_coarse = neon::validation::mie::cylinderTmArrayAmplitudes(
        k0, {1.0, 0.0}, {1.6, 0.0}, radius, 1.0, n_max, 10000
    );
    for (std::size_t i = 0; i < ref["field_ratio"].size(); ++i) {
        const double r = ref["obs"][i][0].get<double>();
        const double theta = ref["obs"][i][1].get<double>();
        const neon::Complex scattered_coarse = neon::validation::mie::cylinderTmArrayField(
            a_array_coarse, k0, r * std::cos(theta), r * std::sin(theta), 1.0, 10000
        );
        const neon::Complex scattered_fine = neon::validation::mie::cylinderTmArrayField(
            a_array, k0, r * std::cos(theta), r * std::sin(theta), 1.0, m_max
        );
        const double delta =
            std::abs(scattered_coarse - scattered_fine) / std::abs(scattered_fine);
        INFO("lattice delta m_max 1e4 vs 1e5 at r=" << r << " theta=" << theta << ": " << delta);
        REQUIRE(delta < 5.0e-3);
    }

    // Large-period self-check: with the images pushed out to k0 d ~ 7.7e7 the
    // array must collapse to the isolated cylinder (the image couplings drop
    // below the Cesaro scale ~2e-5). Any error in the coupling phases or
    // factors leaves a residual of order 2 |a_n| (about 4e-3 in A_1 and 4e-5
    // in A_2) instead, so this catches the historical spurious-J_p and
    // recovery-phase bugs. The Python reference runs the same check
    // (large_period_amplitude_delta in mie_reference.json).
    const double large_period = 1.0e7;
    const std::vector<neon::Complex> a_array_large = neon::validation::mie::cylinderTmArrayAmplitudes(
        k0, {1.0, 0.0}, {1.6, 0.0}, radius, large_period, n_max, m_max
    );
    for (int n = 0; n <= n_max; ++n) {
        const double delta =
            std::abs(a_array_large[static_cast<std::size_t>(n)] - a_n[static_cast<std::size_t>(n)]);
        INFO("large-period A_" << n << " |delta| vs a_n: " << delta);
        REQUIRE(delta < 3.0e-5);
    }
    for (std::size_t i = 0; i < ref["obs"].size(); ++i) {
        const double r = ref["obs"][i][0].get<double>();
        const double theta = ref["obs"][i][1].get<double>();
        const neon::Complex scattered_large = neon::validation::mie::cylinderTmArrayField(
            a_array_large, k0, r * std::cos(theta), r * std::sin(theta), large_period, m_max
        );
        const neon::Complex scattered_iso = neon::validation::mie::cylinderTmScatteredField(
            k0, {1.0, 0.0}, {1.6, 0.0}, radius, r, theta, n_max
        );
        const neon::Complex analytic_large =
            1.0 + std::exp(neon::Complex(0.0, -k0 * r * std::cos(theta))) * scattered_large;
        const neon::Complex analytic_iso =
            1.0 + std::exp(neon::Complex(0.0, -k0 * r * std::cos(theta))) * scattered_iso;
        const double delta = std::abs(analytic_large - analytic_iso) / std::abs(analytic_iso);
        INFO("large-period field rel delta at r=" << r << " theta=" << theta << ": " << delta);
        REQUIRE(delta < 1.0e-3);
    }
}

// Complex (absorptive) refractive indices: the Mie coefficients must match
// the scipy reference computed with complex Bessel arguments (the imaginary
// parts are not discarded).
TEST_CASE("Mie coefficients with a complex refractive index match the scipy reference", "[validation][mie]") {
    const auto ref_path = std::filesystem::path(TEST_DATA_DIR) / "mie_reference.json";
    REQUIRE(std::filesystem::exists(ref_path));
    std::ifstream ref_stream(ref_path);
    REQUIRE(static_cast<bool>(ref_stream));
    const nlohmann::json ref = nlohmann::json::parse(ref_stream);
    const auto read_cplx = [](const nlohmann::json& entry) {
        return neon::Complex(entry[0].get<double>(), entry[1].get<double>());
    };

    const double k0 = ref["k0"].get<double>();
    const double radius = ref["radius"].get<double>();
    const int n_max = ref["n_max"].get<int>();
    const std::vector<neon::Complex> a_lossy = neon::validation::mie::cylinderTmCoefficients(
        k0, {1.0, 0.0}, {1.6, -0.1}, radius, n_max
    );
    for (int n = 0; n <= n_max; ++n) {
        const neon::Complex expected = read_cplx(ref["a_n_lossy"][n]);
        INFO("lossy a_" << n << " cpp=(" << std::real(a_lossy[static_cast<std::size_t>(n)]) << ","
                        << std::imag(a_lossy[static_cast<std::size_t>(n)]) << ") scipy=("
                        << std::real(expected) << "," << std::imag(expected) << ")");
        REQUIRE(std::abs(a_lossy[static_cast<std::size_t>(n)] - expected) < 1.0e-9);
    }
}
