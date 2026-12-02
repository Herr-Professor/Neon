#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "neon/Types.hpp"

namespace neon {

enum class StructureType { Rectangle, Circle };
enum class SourceType { PlaneWaveLine, Point, Manufactured };
enum class SolverType { SparseLU, BiCGSTAB };
enum class AbsorberMode { None, Sponge, PML };

// How structures are mapped to the grid. Staircase samples the permittivity at
// each node. Arithmetic area-averages it over the cell centred on the node.
enum class GeometryAveraging { Staircase, Arithmetic };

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
    // Periodic y-boundaries: the interior rows couple across the seam (row 1
    // neighbors row ny-2) instead of terminating on Dirichlet walls. This admits
    // the y-uniform plane-wave mode (longitudinal wavenumber k0 exactly), making
    // the forward/backward decomposition and 1D slab benchmarks exact. Intended
    // for full-height sources and structures at normal incidence; the outer
    // rows 0 and ny-1 stay decoupled Dirichlet rows.
    bool periodic_y{false};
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
    // Manufactured-solution source: analytic field
    //   E_mms(x, y) = sin(pi * mode_x * (x - origin_x) / Lx) * sin(pi * mode_y * (y - origin_y) / Ly)
    // with Lx = (nx - 1) * dx, Ly = (ny - 1) * dy, and forcing
    //   f = (k0^2 * eps_r - a^2 - b^2) * E_mms,  a = pi * mode_x / Lx, b = pi * mode_y / Ly.
    // The analytic field vanishes on the outermost grid ring, matching the homogeneous
    // Dirichlet boundary rows, so the numeric solution can be compared exactly with E_mms.
    int manufactured_mode_x{1};
    int manufactured_mode_y{1};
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

// Reference-normalized observables.
//
// When enabled, every solve is accompanied by a reference solve on the identical
// configuration with structures removed (homogeneous_reference = true). The complex
// transmission/reflection coefficients are then
//   t = A_forward_right(slab) / A_forward_right(reference),
//   r = A_backward_left(slab)  / A_forward_left(reference),
// where A are the line-averaged complex wave amplitudes extracted from the
// forward/backward decomposition in homogeneous regions. Power-like observables are
// T = |t|^2, R = |r|^2, and the energy-closure error is 1 - T - R (lossless case;
// identical quantity is reported as absorption for lossy cases).
struct ReferenceObservablesConfig {
    bool enabled{false};
    bool homogeneous_reference{true};
    bool write_reference_field{false};
};

struct ObservablesConfig {
    bool report_legacy_proxies{true};
    ReferenceObservablesConfig reference{};
};

struct SimulationConfig {
    SimulationSettings simulation{};
    GridSpec grid{};
    PhysicsSpec physics{};
    std::vector<StructureSpec> structures;
    GeometryAveraging geometry_averaging{GeometryAveraging::Staircase};
    SourceSpec source{};
    MonitorSpec monitors{};
    SolverSpec solver{};
    SweepSpec sweep{};
    ObservablesConfig observables{};
    std::filesystem::path input_file;
    nlohmann::json raw_json;
};

SimulationConfig loadConfig(const std::filesystem::path& path);
nlohmann::json configToJson(const SimulationConfig& config, double wavelength_override = -1.0);
std::string absorberModeToString(AbsorberMode value);
std::string solverTypeToString(SolverType value);

}  // namespace neon
