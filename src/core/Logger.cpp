#include "neon/Logger.hpp"

#include <iostream>
#include <sstream>

namespace neon {

Logger::Logger(const bool verbose) : verbose_(verbose) {}

void Logger::log(const std::string& message) {
    lines_.push_back(message);
    if (verbose_) {
        std::cout << message << '\n';
    }
}

const std::vector<std::string>& Logger::lines() const noexcept { return lines_; }

std::string Logger::joined() const {
    std::ostringstream buffer;
    for (const auto& line : lines_) {
        buffer << line << '\n';
    }
    return buffer.str();
}

}  // namespace neon

