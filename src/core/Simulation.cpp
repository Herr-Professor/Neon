#include "neon/Simulation.hpp"

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "neon/BoundaryCondition.hpp"
#include "neon/Grid2D.hpp"
#include "neon/HelmholtzAssembler.hpp"
#include "neon/LinearSolver.hpp"
#include "neon/Logger.hpp"
#include "neon/OutputManager.hpp"
#include "neon/PostProcessor.hpp"
#include "neon/SourceModel.hpp"
#include "neon/StructureBuilder.hpp"

namespace neon {
namespace {

std::string formatWavelengthTag(const double wavelength) {
    std::ostringstream buffer;
    buffer << std::fixed << std::setprecision(4) << wavelength;
    std::string tag = buffer.str();
    for (char& ch : tag) {
        if (ch == '.') {
            ch = '_';
        }
    }
    return tag;
}

SummaryMetrics runSingleCase(
    const SimulationConfig& config,
    const double wavelength,
    const std::filesystem::path& output_directory
) {
    Logger logger(config.simulation.verbose);
    logger.log("Starting Neon simulation: " + config.simulation.name);

    Grid2D grid(config.grid);
    logger.log("Grid: " + std::to_string(grid.nx()) + " x " + std::to_string(grid.ny()));

    PhysicsSpec physics = config.physics;
    physics.wavelength = wavelength;

    MaterialMap materials =
        StructureBuilder::build(grid, physics.background_permittivity, config.structures);
    logger.log("Assigned " + std::to_string(config.structures.size()) + " structure region(s).");

    const AbsorbingLayer absorber(physics.absorbing_layer);
    absorber.apply(grid, materials);
    const AbsorberProfile absorber_profile = absorber.buildProfile(grid);
    logger.log(absorber.description());

    const auto source = makeSourceModel(config.source);
    logger.log("Source: " + source->description());

    HelmholtzAssembler assembler;
    LinearSystem system = assembler.assemble(grid, materials, absorber_profile, *source, physics);
    logger.log("Assembled sparse Helmholtz system with " +
               std::to_string(system.matrix.nonZeros()) + " nonzero entries.");

    LinearSolver solver(config.solver);
    SolverResult solver_result = solver.solve(system);
    VectorXcd field = solver_result.solution;
    logger.log("Solver requested: " + solver_result.report.requested_solver);
    logger.log("Solver used: " + solver_result.report.used_solver);
    logger.log("Solver fallback used: " + std::string(solver_result.report.fallback_used ? "true" : "false"));
    logger.log("Solver iterations: " + std::to_string(solver_result.report.iterations));
    logger.log("Solver estimated error: " + std::to_string(solver_result.report.estimated_error));
    logger.log("Linear system solved.");

    PostProcessor post(grid, physics, config.monitors);
    PostProcessResult result = post.analyze(field);
    logger.log("Post-processing complete.");

    logger.log("Peak intensity: " + std::to_string(result.metrics.max_intensity));
    logger.log("Transmission proxy: " + std::to_string(result.metrics.transmission_proxy));
    logger.log("Reflection proxy: " + std::to_string(result.metrics.reflection_proxy));
    logger.log(
        "Benchmark normalized transmission: " +
        std::to_string(result.metrics.benchmark_normalized_transmission)
    );
    logger.log(
        "Benchmark normalized reflection: " +
        std::to_string(result.metrics.benchmark_normalized_reflection)
    );
    logger.log("Left reflection ratio: " + std::to_string(result.metrics.left_reflection_ratio));
    logger.log("Right backscatter ratio: " + std::to_string(result.metrics.right_backscatter_ratio));

    OutputManager::writeSingleRun(
        output_directory,
        config,
        wavelength,
        grid,
        materials,
        result,
        solver_result.report,
        logger.joined()
    );

    return result.metrics;
}

}  // namespace

Simulation::Simulation(SimulationConfig config) : config_(std::move(config)) {}

int Simulation::run() const {
    const std::filesystem::path base_output = config_.simulation.output_directory;

    if (!config_.sweep.enabled) {
        runSingleCase(config_, config_.physics.wavelength, base_output);
        return 0;
    }

    if (config_.sweep.wavelengths.empty()) {
        throw std::runtime_error("Sweep is enabled but no wavelengths were provided.");
    }

    std::vector<SweepResultRow> rows;
    rows.reserve(config_.sweep.wavelengths.size());

    for (const double wavelength : config_.sweep.wavelengths) {
        const std::filesystem::path run_directory =
            base_output / ("lambda_" + formatWavelengthTag(wavelength));
        SummaryMetrics metrics = runSingleCase(config_, wavelength, run_directory);
        rows.push_back({.wavelength = wavelength, .metrics = metrics});
    }

    OutputManager::writeSweepSummary(base_output, rows);
    return 0;
}

}  // namespace neon
