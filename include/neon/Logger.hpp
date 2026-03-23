#pragma once

#include <string>
#include <vector>

namespace neon {

class Logger {
  public:
    explicit Logger(bool verbose = false);

    void log(const std::string& message);
    [[nodiscard]] const std::vector<std::string>& lines() const noexcept;
    [[nodiscard]] std::string joined() const;

  private:
    bool verbose_;
    std::vector<std::string> lines_;
};

}  // namespace neon

