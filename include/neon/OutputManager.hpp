#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/LinearSolver.hpp"
#include "neon/MaterialMap.hpp"
#include "neon/PostProcessor.hpp"

namespace neon {

struct SweepResultRow {
    double wavelength{0.0};
    SummaryMetrics metrics{};
};

class OutputManager {
  public:
    static void writeSingleRun(
        const std::filesystem::path& output_directory,
        const SimulationConfig& config,
        double wavelength,
        const Grid2D& grid,
        const MaterialMap& materials,
        const PostProcessResult& result,
        const SolverReport& solver_report,
        const std::string& log_text
    );

    static void writeSweepSummary(
        const std::filesystem::path& output_directory,
        const std::vector<SweepResultRow>& rows
    );
};

}  // namespace neon
