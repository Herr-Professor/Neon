#pragma once

#include "neon/Config.hpp"

namespace neon {

class Simulation {
  public:
    explicit Simulation(SimulationConfig config);

    int run() const;

  private:
    SimulationConfig config_;
};

}  // namespace neon

