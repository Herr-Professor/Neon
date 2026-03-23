#include <exception>
#include <iostream>
#include <string>

#include "neon/Config.hpp"
#include "neon/Simulation.hpp"

namespace {

void printUsage() {
    std::cout << "Usage: neon_run --config <path-to-config.json>\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string config_path;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                printUsage();
                return 0;
            } else {
                std::cerr << "Unknown argument: " << arg << '\n';
                printUsage();
                return 1;
            }
        }

        if (config_path.empty()) {
            printUsage();
            return 1;
        }

        neon::Simulation simulation(neon::loadConfig(config_path));
        return simulation.run();
    } catch (const std::exception& error) {
        std::cerr << "Neon failed: " << error.what() << '\n';
        return 1;
    }
}
