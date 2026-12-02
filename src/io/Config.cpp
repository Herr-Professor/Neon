#include "neon/Config.hpp"

#include <fstream>
#include <stdexcept>

namespace neon {
namespace {

Complex parseComplex(const nlohmann::json& value) {
    if (value.is_number()) {
        return Complex(value.get<double>(), 0.0);
    }
    if (value.is_array() && value.size() == 2) {
        return Complex(value.at(0).get<double>(), value.at(1).get<double>());
    }
    if (value.is_object()) {
        return Complex(value.value("real", 0.0), value.value("imag", 0.0));
    }
    throw std::runtime_error("Expected a complex number encoded as a number, [re, im], or {real, imag}.");
}

std::string requireString(const nlohmann::json& object, const char* key) {
    if (!object.contains(key)) {
        throw std::runtime_error(std::string("Missing required key: ") + key);
    }
    return object.at(key).get<std::string>();
}

int resolveIndex(int index, const int size, const char* field_name) {
    const int resolved = index >= 0 ? index : size + index;
    if (resolved < 0 || resolved >= size) {
        throw std::runtime_error(std::string("Resolved index for ") + field_name + " is out of range.");
    }
    return resolved;
}

StructureType parseStructureType(const std::string& value) {
    if (value == "rectangle") {
        return StructureType::Rectangle;
    }
    if (value == "circle") {
        return StructureType::Circle;
    }
    throw std::runtime_error("Unsupported structure type: " + value);
}

SourceType parseSourceType(const std::string& value) {
    if (value == "plane_wave_line") {
        return SourceType::PlaneWaveLine;
    }
    if (value == "point") {
        return SourceType::Point;
    }
    if (value == "manufactured") {
        return SourceType::Manufactured;
    }
    throw std::runtime_error("Unsupported source type: " + value);
}

SolverType parseSolverType(const std::string& value) {
    if (value == "sparse_lu") {
        return SolverType::SparseLU;
    }
    if (value == "bicgstab") {
        return SolverType::BiCGSTAB;
    }
    throw std::runtime_error("Unsupported solver type: " + value);
}

AbsorberMode parseAbsorberMode(const std::string& value) {
    if (value == "none") {
        return AbsorberMode::None;
    }
    if (value == "sponge") {
        return AbsorberMode::Sponge;
    }
    if (value == "pml") {
        return AbsorberMode::PML;
    }
    throw std::runtime_error("Unsupported absorber mode: " + value);
}

std::string structureTypeToString(const StructureType value) {
    switch (value) {
        case StructureType::Rectangle:
            return "rectangle";
        case StructureType::Circle:
            return "circle";
    }
    return "unknown";
}

std::string sourceTypeToString(const SourceType value) {
    switch (value) {
        case SourceType::PlaneWaveLine:
            return "plane_wave_line";
        case SourceType::Point:
            return "point";
        case SourceType::Manufactured:
            return "manufactured";
    }
    return "unknown";
}

nlohmann::json complexToJson(const Complex value) {
    return nlohmann::json{{"real", std::real(value)}, {"imag", std::imag(value)}};
}

void parseSpongeConfig(const nlohmann::json& value, SpongeLayerConfig& sponge) {
    sponge.cells = value.value("cells", sponge.cells);
    sponge.strength = value.value("strength", sponge.strength);
    sponge.polynomial_order = value.value("polynomial_order", sponge.polynomial_order);
}

void parsePmlConfig(const nlohmann::json& value, PmlConfig& pml) {
    pml.cells = value.value("cells", pml.cells);
    pml.max_stretch = value.value("max_stretch", pml.max_stretch);
    pml.polynomial_order = value.value("polynomial_order", pml.polynomial_order);
}

}  // namespace

std::string absorberModeToString(const AbsorberMode value) {
    switch (value) {
        case AbsorberMode::None:
            return "none";
        case AbsorberMode::Sponge:
            return "sponge";
        case AbsorberMode::PML:
            return "pml";
    }
    return "unknown";
}

std::string solverTypeToString(const SolverType value) {
    switch (value) {
        case SolverType::SparseLU:
            return "sparse_lu";
        case SolverType::BiCGSTAB:
            return "bicgstab";
    }
    return "unknown";
}

SimulationConfig loadConfig(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open configuration file: " + path.string());
    }

    nlohmann::json json;
    input >> json;

    SimulationConfig config;
    config.raw_json = json;
    config.input_file = path;

    if (json.contains("simulation")) {
        const auto& simulation = json.at("simulation");
        config.simulation.name = simulation.value("name", path.stem().string());
        if (simulation.contains("output_directory")) {
            config.simulation.output_directory =
                std::filesystem::path(simulation.at("output_directory").get<std::string>());
        } else {
            config.simulation.output_directory = std::filesystem::path("output") / config.simulation.name;
        }
        config.simulation.verbose = simulation.value("verbose", false);
        config.simulation.write_vtk = simulation.value("write_vtk", false);
    } else {
        config.simulation.name = path.stem().string();
        config.simulation.output_directory = std::filesystem::path("output") / config.simulation.name;
    }

    if (config.simulation.output_directory.is_relative()) {
        config.simulation.output_directory =
            std::filesystem::current_path() / config.simulation.output_directory;
    }

    if (!json.contains("grid")) {
        throw std::runtime_error("Configuration is missing the grid section.");
    }
    const auto& grid = json.at("grid");
    config.grid.nx = grid.at("nx").get<int>();
    config.grid.ny = grid.at("ny").get<int>();
    config.grid.dx = grid.at("dx").get<double>();
    config.grid.dy = grid.at("dy").get<double>();
    config.grid.origin_x = grid.value("origin_x", 0.0);
    config.grid.origin_y = grid.value("origin_y", 0.0);
    config.grid.periodic_y = grid.value("periodic_y", false);

    if (!json.contains("physics")) {
        throw std::runtime_error("Configuration is missing the physics section.");
    }
    const auto& physics = json.at("physics");
    config.physics.wavelength = physics.at("wavelength").get<double>();
    config.physics.background_permittivity = parseComplex(physics.at("background_permittivity"));
    if (physics.contains("absorbing_layer")) {
        const auto& absorbing = physics.at("absorbing_layer");
        config.physics.absorbing_layer.enabled = absorbing.value("enabled", true);
        if (!config.physics.absorbing_layer.enabled) {
            config.physics.absorbing_layer.mode = AbsorberMode::None;
        } else {
            const std::string mode_value =
                absorbing.value("mode", absorbing.contains("pml") ? "pml" : "sponge");
            config.physics.absorbing_layer.mode = parseAbsorberMode(mode_value);
        }

        if (absorbing.contains("sponge")) {
            parseSpongeConfig(absorbing.at("sponge"), config.physics.absorbing_layer.sponge);
        } else {
            parseSpongeConfig(absorbing, config.physics.absorbing_layer.sponge);
        }

        if (absorbing.contains("pml")) {
            parsePmlConfig(absorbing.at("pml"), config.physics.absorbing_layer.pml);
        } else if (config.physics.absorbing_layer.mode == AbsorberMode::PML ||
                   absorbing.contains("max_stretch")) {
            parsePmlConfig(absorbing, config.physics.absorbing_layer.pml);
        }
    }

    if (json.contains("structures")) {
        for (const auto& entry : json.at("structures")) {
            StructureSpec structure;
            structure.type = parseStructureType(requireString(entry, "type"));
            structure.name = entry.value("name", "structure");
            structure.center_x = entry.value("center", std::vector<double>{0.0, 0.0}).at(0);
            structure.center_y = entry.value("center", std::vector<double>{0.0, 0.0}).at(1);
            structure.permittivity = parseComplex(entry.at("permittivity"));

            if (structure.type == StructureType::Rectangle) {
                const auto size = entry.at("size").get<std::vector<double>>();
                if (size.size() != 2) {
                    throw std::runtime_error("Rectangle structure size must have two entries.");
                }
                structure.size_x = size[0];
                structure.size_y = size[1];
            } else {
                structure.radius = entry.at("radius").get<double>();
            }

            config.structures.push_back(structure);
        }
    }

    if (json.contains("geometry")) {
        const std::string averaging = json.at("geometry").value("averaging", "staircase");
        if (averaging == "arithmetic") {
            config.geometry_averaging = GeometryAveraging::Arithmetic;
        } else if (averaging != "staircase") {
            throw std::runtime_error("Unsupported geometry.averaging: " + averaging);
        }
    }

    if (!json.contains("source")) {
        throw std::runtime_error("Configuration is missing the source section.");
    }
    const auto& source = json.at("source");
    config.source.type = parseSourceType(requireString(source, "type"));
    config.source.amplitude = parseComplex(source.value("amplitude", nlohmann::json(1.0)));
    config.source.x_index = source.value("x_index", 0);
    config.source.y_min_index = source.value("y_min_index", 0);
    config.source.y_max_index = source.value("y_max_index", -1);
    config.source.incident_angle_deg = source.value("incident_angle_deg", 0.0);
    config.source.phase_origin_x = source.value("phase_origin_x", 0.0);
    config.source.phase_origin_y = source.value("phase_origin_y", 0.0);
    config.source.i_index = source.value("i_index", 0);
    config.source.j_index = source.value("j_index", 0);
    config.source.gaussian_width_cells = source.value("gaussian_width_cells", 0.0);
    config.source.manufactured_mode_x = source.value("manufactured_mode_x", 1);
    config.source.manufactured_mode_y = source.value("manufactured_mode_y", 1);

    if (json.contains("monitors")) {
        const auto& monitors = json.at("monitors");
        config.monitors.enabled = monitors.value("enabled", true);
        config.monitors.left_x_index = monitors.value("left_x_index", 1);
        config.monitors.right_x_index = monitors.value("right_x_index", -2);
        config.monitors.y_min_index = monitors.value("y_min_index", 0);
        config.monitors.y_max_index = monitors.value("y_max_index", -1);
    }

    if (json.contains("solver")) {
        const auto& solver = json.at("solver");
        config.solver.type = parseSolverType(solver.value("type", "sparse_lu"));
        config.solver.tolerance = solver.value("tolerance", 1.0e-10);
        config.solver.max_iterations = solver.value("max_iterations", 4000);
        config.solver.allow_fallback_to_sparse_lu =
            solver.value("allow_fallback_to_sparse_lu", true);
    }

    if (json.contains("sweep")) {
        const auto& sweep = json.at("sweep");
        config.sweep.enabled = sweep.value("enabled", false);
        config.sweep.wavelengths = sweep.value("wavelengths", std::vector<double>{});
    }

    if (json.contains("observables")) {
        const auto& observables = json.at("observables");
        config.observables.report_legacy_proxies = observables.value("report_legacy_proxies", true);
        if (observables.contains("reference")) {
            const auto& reference = observables.at("reference");
            config.observables.reference.enabled = reference.value("enabled", false);
            config.observables.reference.homogeneous_reference =
                reference.value("homogeneous_reference", true);
            config.observables.reference.write_reference_field =
                reference.value("write_reference_field", false);
        }
    }

    config.source.y_min_index = resolveIndex(config.source.y_min_index, config.grid.ny, "source.y_min_index");
    config.source.y_max_index = resolveIndex(config.source.y_max_index, config.grid.ny, "source.y_max_index");
    config.monitors.left_x_index =
        resolveIndex(config.monitors.left_x_index, config.grid.nx, "monitors.left_x_index");
    config.monitors.right_x_index =
        resolveIndex(config.monitors.right_x_index, config.grid.nx, "monitors.right_x_index");
    config.monitors.y_min_index =
        resolveIndex(config.monitors.y_min_index, config.grid.ny, "monitors.y_min_index");
    config.monitors.y_max_index =
        resolveIndex(config.monitors.y_max_index, config.grid.ny, "monitors.y_max_index");

    if (config.source.y_min_index > config.source.y_max_index) {
        throw std::runtime_error("source.y_min_index must be <= source.y_max_index.");
    }
    if (config.monitors.y_min_index > config.monitors.y_max_index) {
        throw std::runtime_error("monitors.y_min_index must be <= monitors.y_max_index.");
    }

    return config;
}

nlohmann::json configToJson(const SimulationConfig& config, const double wavelength_override) {
    const double wavelength =
        wavelength_override > 0.0 ? wavelength_override : config.physics.wavelength;

    nlohmann::json json;
    json["simulation"] = {
        {"name", config.simulation.name},
        {"output_directory", config.simulation.output_directory.string()},
        {"verbose", config.simulation.verbose},
        {"write_vtk", config.simulation.write_vtk},
    };
    json["grid"] = {
        {"nx", config.grid.nx},
        {"ny", config.grid.ny},
        {"dx", config.grid.dx},
        {"dy", config.grid.dy},
        {"origin_x", config.grid.origin_x},
        {"origin_y", config.grid.origin_y},
        {"periodic_y", config.grid.periodic_y},
    };
    json["physics"] = {
        {"wavelength", wavelength},
        {"background_permittivity", complexToJson(config.physics.background_permittivity)},
        {"absorbing_layer",
         {
             {"enabled", config.physics.absorbing_layer.enabled},
             {"mode", absorberModeToString(config.physics.absorbing_layer.mode)},
             {"sponge",
              {
                  {"cells", config.physics.absorbing_layer.sponge.cells},
                  {"strength", config.physics.absorbing_layer.sponge.strength},
                  {"polynomial_order", config.physics.absorbing_layer.sponge.polynomial_order},
              }},
             {"pml",
              {
                  {"cells", config.physics.absorbing_layer.pml.cells},
                  {"max_stretch", config.physics.absorbing_layer.pml.max_stretch},
                  {"polynomial_order", config.physics.absorbing_layer.pml.polynomial_order},
              }},
         }},
    };

    json["geometry"] = {
        {"averaging",
         config.geometry_averaging == GeometryAveraging::Arithmetic ? "arithmetic" : "staircase"},
    };

    json["structures"] = nlohmann::json::array();
    for (const auto& structure : config.structures) {
        nlohmann::json entry = {
            {"type", structureTypeToString(structure.type)},
            {"name", structure.name},
            {"center", {structure.center_x, structure.center_y}},
            {"permittivity", complexToJson(structure.permittivity)},
        };
        if (structure.type == StructureType::Rectangle) {
            entry["size"] = {structure.size_x, structure.size_y};
        } else {
            entry["radius"] = structure.radius;
        }
        json["structures"].push_back(entry);
    }

    json["source"] = {
        {"type", sourceTypeToString(config.source.type)},
        {"amplitude", complexToJson(config.source.amplitude)},
        {"x_index", config.source.x_index},
        {"y_min_index", config.source.y_min_index},
        {"y_max_index", config.source.y_max_index},
        {"incident_angle_deg", config.source.incident_angle_deg},
        {"phase_origin_x", config.source.phase_origin_x},
        {"phase_origin_y", config.source.phase_origin_y},
        {"i_index", config.source.i_index},
        {"j_index", config.source.j_index},
        {"gaussian_width_cells", config.source.gaussian_width_cells},
        {"manufactured_mode_x", config.source.manufactured_mode_x},
        {"manufactured_mode_y", config.source.manufactured_mode_y},
    };

    json["monitors"] = {
        {"enabled", config.monitors.enabled},
        {"left_x_index", config.monitors.left_x_index},
        {"right_x_index", config.monitors.right_x_index},
        {"y_min_index", config.monitors.y_min_index},
        {"y_max_index", config.monitors.y_max_index},
    };

    json["solver"] = {
        {"type", solverTypeToString(config.solver.type)},
        {"tolerance", config.solver.tolerance},
        {"max_iterations", config.solver.max_iterations},
        {"allow_fallback_to_sparse_lu", config.solver.allow_fallback_to_sparse_lu},
    };

    json["sweep"] = {
        {"enabled", config.sweep.enabled},
        {"wavelengths", config.sweep.wavelengths},
    };

    json["observables"] = {
        {"report_legacy_proxies", config.observables.report_legacy_proxies},
        {"reference",
         {
             {"enabled", config.observables.reference.enabled},
             {"homogeneous_reference", config.observables.reference.homogeneous_reference},
             {"write_reference_field", config.observables.reference.write_reference_field},
         }},
    };

    return json;
}

}  // namespace neon
