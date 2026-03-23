#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "neon/Types.hpp"

namespace neon {

enum class StructureType { Rectangle, Circle };
enum class SourceType { PlaneWaveLine, Point };
enum class SolverType { SparseLU, BiCGSTAB };
enum class AbsorberMode { None, Sponge, PML };

struct SimulationSettings {
    std::string name{"neon_case"};
    std::filesystem::path output_directory{"output/neon_case"};
    bool verbose{false};
    bool write_vtk{false};
};

struct GridSpec {
    int nx{0};
    int ny{0};
    double dx{0.0};
    double dy{0.0};
    double origin_x{0.0};
    double origin_y{0.0};
};

struct SpongeLayerConfig {
    int cells{12};
    double strength{2.5};
    int polynomial_order{2};
};

struct PmlConfig {
    int cells{12};
    double max_stretch{2.0};
    int polynomial_order{2};
};

struct AbsorbingLayerConfig {
    bool enabled{true};
    AbsorberMode mode{AbsorberMode::Sponge};
    SpongeLayerConfig sponge{};
    PmlConfig pml{};
};

struct PhysicsSpec {
    double wavelength{1.0};
    Complex background_permittivity{1.0, 0.0};
    AbsorbingLayerConfig absorbing_layer{};
};

struct StructureSpec {
    StructureType type{StructureType::Rectangle};
    std::string name{"structure"};
    double center_x{0.0};
    double center_y{0.0};
    double size_x{0.0};
    double size_y{0.0};
    double radius{0.0};
    Complex permittivity{1.0, 0.0};
};

struct SourceSpec {
    SourceType type{SourceType::PlaneWaveLine};
    Complex amplitude{1.0, 0.0};
    int x_index{0};
    int y_min_index{0};
    int y_max_index{-1};
    double incident_angle_deg{0.0};
    double phase_origin_x{0.0};
    double phase_origin_y{0.0};
    int i_index{0};
    int j_index{0};
    double gaussian_width_cells{0.0};
};

struct MonitorSpec {
    bool enabled{true};
    int left_x_index{1};
    int right_x_index{-2};
    int y_min_index{0};
    int y_max_index{-1};
};

struct SolverSpec {
    SolverType type{SolverType::SparseLU};
    double tolerance{1.0e-10};
    int max_iterations{4000};
    bool allow_fallback_to_sparse_lu{true};
};

struct SweepSpec {
    bool enabled{false};
    std::vector<double> wavelengths;
};

struct SimulationConfig {
    SimulationSettings simulation{};
    GridSpec grid{};
    PhysicsSpec physics{};
    std::vector<StructureSpec> structures;
    SourceSpec source{};
    MonitorSpec monitors{};
    SolverSpec solver{};
    SweepSpec sweep{};
    std::filesystem::path input_file;
    nlohmann::json raw_json;
};

SimulationConfig loadConfig(const std::filesystem::path& path);
nlohmann::json configToJson(const SimulationConfig& config, double wavelength_override = -1.0);
std::string absorberModeToString(AbsorberMode value);
std::string solverTypeToString(SolverType value);

}  // namespace neon
