#include "neon/OutputManager.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace neon {
namespace {

void writeMatrixCsv(const std::filesystem::path& path, const Eigen::MatrixXd& matrix) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }

    out << std::setprecision(16);
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            out << matrix(row, col);
            if (col + 1 < matrix.cols()) {
                out << ',';
            }
        }
        out << '\n';
    }
}

void writeVectorCsv(const std::filesystem::path& path, const std::vector<double>& values, const char* label) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }

    out << "index," << label << '\n';
    out << std::setprecision(16);
    for (std::size_t i = 0; i < values.size(); ++i) {
        out << i << ',' << values[i] << '\n';
    }
}

void writeLineSamplesCsv(const std::filesystem::path& path, const std::vector<LineSample>& samples) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }

    out << "position,real,imag,intensity,phase,forward_flux,backward_flux,"
           "forward_amplitude_real,forward_amplitude_imag,backward_amplitude_real,"
           "backward_amplitude_imag\n";
    out << std::setprecision(16);
    for (const auto& sample : samples) {
        out << sample.position << ',' << sample.real_part << ',' << sample.imag_part << ','
            << sample.intensity << ',' << sample.phase << ',' << sample.forward_flux << ','
            << sample.backward_flux << ',' << std::real(sample.forward_amplitude) << ','
            << std::imag(sample.forward_amplitude) << ',' << std::real(sample.backward_amplitude)
            << ',' << std::imag(sample.backward_amplitude) << '\n';
    }
}

void writeSummaryCsv(const std::filesystem::path& path, const SummaryMetrics& metrics) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }

    out << std::setprecision(16);
    out << "metric,value\n";
    out << "max_intensity," << metrics.max_intensity << '\n';
    out << "mean_intensity," << metrics.mean_intensity << '\n';
    out << "total_forward_flux_left," << metrics.total_forward_flux_left << '\n';
    out << "total_backward_flux_left," << metrics.total_backward_flux_left << '\n';
    out << "total_forward_flux_right," << metrics.total_forward_flux_right << '\n';
    out << "total_backward_flux_right," << metrics.total_backward_flux_right << '\n';
    out << "net_flux_left," << metrics.net_flux_left << '\n';
    out << "net_flux_right," << metrics.net_flux_right << '\n';
    out << "transmission_proxy," << metrics.transmission_proxy << '\n';
    out << "reflection_proxy," << metrics.reflection_proxy << '\n';
    out << "benchmark_proxy_total," << metrics.benchmark_proxy_total << '\n';
    out << "benchmark_normalized_transmission," << metrics.benchmark_normalized_transmission << '\n';
    out << "benchmark_normalized_reflection," << metrics.benchmark_normalized_reflection << '\n';
    out << "left_reflection_ratio," << metrics.left_reflection_ratio << '\n';
    out << "right_backscatter_ratio," << metrics.right_backscatter_ratio << '\n';
    out << "forward_amplitude_left_real," << std::real(metrics.forward_amplitude_left) << '\n';
    out << "forward_amplitude_left_imag," << std::imag(metrics.forward_amplitude_left) << '\n';
    out << "backward_amplitude_left_real," << std::real(metrics.backward_amplitude_left) << '\n';
    out << "backward_amplitude_left_imag," << std::imag(metrics.backward_amplitude_left) << '\n';
    out << "forward_amplitude_right_real," << std::real(metrics.forward_amplitude_right) << '\n';
    out << "forward_amplitude_right_imag," << std::imag(metrics.forward_amplitude_right) << '\n';
    out << "backward_amplitude_right_real," << std::real(metrics.backward_amplitude_right) << '\n';
    out << "backward_amplitude_right_imag," << std::imag(metrics.backward_amplitude_right) << '\n';
    if (metrics.has_reference_observables) {
        out << "reference_transmission_coefficient_real,"
            << std::real(metrics.reference_transmission_coefficient) << '\n';
        out << "reference_transmission_coefficient_imag,"
            << std::imag(metrics.reference_transmission_coefficient) << '\n';
        out << "reference_reflection_coefficient_real,"
            << std::real(metrics.reference_reflection_coefficient) << '\n';
        out << "reference_reflection_coefficient_imag,"
            << std::imag(metrics.reference_reflection_coefficient) << '\n';
        out << "transmission," << metrics.transmission << '\n';
        out << "reflection," << metrics.reflection << '\n';
        out << "energy_closure_error," << metrics.energy_closure_error << '\n';
        out << "absorption," << metrics.absorption << '\n';
    }
}

Eigen::MatrixXd vectorToMatrix(const Grid2D& grid, const VectorXcd& values, const bool real_part) {
    Eigen::MatrixXd matrix(grid.ny(), grid.nx());
    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const Complex value = values(grid.index(i, j));
            matrix(j, i) = real_part ? std::real(value) : std::imag(value);
        }
    }
    return matrix;
}

void writeScalarField(std::ofstream& out, const char* name, const Eigen::MatrixXd& matrix) {
    out << "SCALARS " << name << " double 1\n";
    out << "LOOKUP_TABLE default\n";
    out << std::setprecision(16);
    for (Eigen::Index j = 0; j < matrix.rows(); ++j) {
        for (Eigen::Index i = 0; i < matrix.cols(); ++i) {
            out << matrix(j, i) << '\n';
        }
    }
}

void writeLegacyVtk(
    const std::filesystem::path& path,
    const Grid2D& grid,
    const MaterialMap& materials,
    const PostProcessResult& result
) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing: " + path.string());
    }

    const Eigen::MatrixXd epsilon_real = vectorToMatrix(grid, materials.values(), true);
    const Eigen::MatrixXd epsilon_imag = vectorToMatrix(grid, materials.values(), false);
    Eigen::MatrixXd field_magnitude = result.intensity.array().sqrt().matrix();

    out << "# vtk DataFile Version 3.0\n";
    out << "Neon scalar Helmholtz output\n";
    out << "ASCII\n";
    out << "DATASET STRUCTURED_POINTS\n";
    out << "DIMENSIONS " << grid.nx() << ' ' << grid.ny() << " 1\n";
    out << "ORIGIN " << grid.originX() << ' ' << grid.originY() << " 0\n";
    out << "SPACING " << grid.dx() << ' ' << grid.dy() << " 1\n";
    out << "POINT_DATA " << grid.numPoints() << '\n';

    writeScalarField(out, "field_real", result.field_real);
    writeScalarField(out, "field_imag", result.field_imag);
    writeScalarField(out, "field_magnitude", field_magnitude);
    writeScalarField(out, "intensity", result.intensity);
    writeScalarField(out, "epsilon_real", epsilon_real);
    writeScalarField(out, "epsilon_imag", epsilon_imag);
}

nlohmann::json absorberMetadata(const AbsorbingLayerConfig& absorber) {
    nlohmann::json json = {
        {"enabled", absorber.enabled},
        {"mode", absorberModeToString(absorber.mode)},
    };

    json["sponge"] = {
        {"cells", absorber.sponge.cells},
        {"strength", absorber.sponge.strength},
        {"polynomial_order", absorber.sponge.polynomial_order},
    };
    json["pml"] = {
        {"cells", absorber.pml.cells},
        {"max_stretch", absorber.pml.max_stretch},
        {"polynomial_order", absorber.pml.polynomial_order},
    };
    return json;
}

}  // namespace

void OutputManager::writeSingleRun(
    const std::filesystem::path& output_directory,
    const SimulationConfig& config,
    const double wavelength,
    const Grid2D& grid,
    const MaterialMap& materials,
    const PostProcessResult& result,
    const SolverReport& solver_report,
    const std::string& log_text
) {
    std::filesystem::create_directories(output_directory);

    writeMatrixCsv(output_directory / "field_real.csv", result.field_real);
    writeMatrixCsv(output_directory / "field_imag.csv", result.field_imag);
    writeMatrixCsv(output_directory / "intensity.csv", result.intensity);
    writeMatrixCsv(output_directory / "epsilon_real.csv", vectorToMatrix(grid, materials.values(), true));
    writeMatrixCsv(output_directory / "epsilon_imag.csv", vectorToMatrix(grid, materials.values(), false));
    writeVectorCsv(output_directory / "x_coordinates.csv", result.x_coordinates, "x");
    writeVectorCsv(output_directory / "y_coordinates.csv", result.y_coordinates, "y");
    writeLineSamplesCsv(output_directory / "centerline.csv", result.centerline);
    writeLineSamplesCsv(output_directory / "left_monitor.csv", result.left_monitor);
    writeLineSamplesCsv(output_directory / "right_monitor.csv", result.right_monitor);
    writeSummaryCsv(output_directory / "summary.csv", result.metrics);

    if (config.simulation.write_vtk) {
        writeLegacyVtk(output_directory / "fields.vtk", grid, materials, result);
    }

    {
        std::ofstream out(output_directory / "config_used.json");
        if (!out) {
            throw std::runtime_error("Failed to write config_used.json");
        }
        out << std::setw(2) << configToJson(config, wavelength) << '\n';
    }

    {
        nlohmann::json metadata = {
            {"wavelength", wavelength},
            {"write_vtk", config.simulation.write_vtk},
            {"absorber", absorberMetadata(config.physics.absorbing_layer)},
            {"solver",
             {
                 {"requested_solver", solver_report.requested_solver},
                 {"used_solver", solver_report.used_solver},
                 {"fallback_used", solver_report.fallback_used},
                 {"iterations", solver_report.iterations},
                 {"estimated_error", solver_report.estimated_error},
             }},
        };

        std::ofstream out(output_directory / "run_metadata.json");
        if (!out) {
            throw std::runtime_error("Failed to write run_metadata.json");
        }
        out << std::setw(2) << metadata << '\n';
    }

    {
        std::ofstream out(output_directory / "run.log");
        if (!out) {
            throw std::runtime_error("Failed to write run.log");
        }
        out << log_text;
    }
}

void OutputManager::writeSweepSummary(
    const std::filesystem::path& output_directory,
    const std::vector<SweepResultRow>& rows
) {
    std::filesystem::create_directories(output_directory);
    std::ofstream out(output_directory / "sweep_summary.csv");
    if (!out) {
        throw std::runtime_error("Failed to write sweep_summary.csv");
    }

    out << std::setprecision(16);
    out << "wavelength,max_intensity,mean_intensity,transmission_proxy,reflection_proxy,"
           "benchmark_proxy_total,benchmark_normalized_transmission,benchmark_normalized_reflection,"
           "net_flux_left,net_flux_right,total_forward_flux_right,total_backward_flux_left,"
           "left_reflection_ratio,right_backscatter_ratio,"
           "forward_amplitude_left_real,forward_amplitude_left_imag,"
           "backward_amplitude_left_real,backward_amplitude_left_imag,"
           "forward_amplitude_right_real,forward_amplitude_right_imag,"
           "backward_amplitude_right_real,backward_amplitude_right_imag,"
           "reference_transmission_coefficient_real,reference_transmission_coefficient_imag,"
           "reference_reflection_coefficient_real,reference_reflection_coefficient_imag,"
           "transmission,reflection,energy_closure_error,absorption\n";
    for (const auto& row : rows) {
        out << row.wavelength << ',' << row.metrics.max_intensity << ',' << row.metrics.mean_intensity
            << ',' << row.metrics.transmission_proxy << ',' << row.metrics.reflection_proxy << ','
            << row.metrics.benchmark_proxy_total << ','
            << row.metrics.benchmark_normalized_transmission << ','
            << row.metrics.benchmark_normalized_reflection << ','
            << row.metrics.net_flux_left << ',' << row.metrics.net_flux_right << ','
            << row.metrics.total_forward_flux_right << ',' << row.metrics.total_backward_flux_left
            << ',' << row.metrics.left_reflection_ratio << ','
            << row.metrics.right_backscatter_ratio << ','
            << std::real(row.metrics.forward_amplitude_left) << ','
            << std::imag(row.metrics.forward_amplitude_left) << ','
            << std::real(row.metrics.backward_amplitude_left) << ','
            << std::imag(row.metrics.backward_amplitude_left) << ','
            << std::real(row.metrics.forward_amplitude_right) << ','
            << std::imag(row.metrics.forward_amplitude_right) << ','
            << std::real(row.metrics.backward_amplitude_right) << ','
            << std::imag(row.metrics.backward_amplitude_right) << ','
            << std::real(row.metrics.reference_transmission_coefficient) << ','
            << std::imag(row.metrics.reference_transmission_coefficient) << ','
            << std::real(row.metrics.reference_reflection_coefficient) << ','
            << std::imag(row.metrics.reference_reflection_coefficient) << ','
            << row.metrics.transmission << ',' << row.metrics.reflection << ','
            << row.metrics.energy_closure_error << ',' << row.metrics.absorption << '\n';
    }
}

}  // namespace neon
