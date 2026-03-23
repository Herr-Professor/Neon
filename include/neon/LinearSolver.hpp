#pragma once

#include <string>

#include "neon/Config.hpp"
#include "neon/LinearSystem.hpp"

namespace neon {

struct SolverReport {
    std::string requested_solver{"sparse_lu"};
    std::string used_solver{"sparse_lu"};
    bool fallback_used{false};
    int iterations{0};
    double estimated_error{0.0};
};

struct SolverResult {
    VectorXcd solution;
    SolverReport report;
};

class LinearSolver {
  public:
    explicit LinearSolver(SolverSpec spec);

    [[nodiscard]] SolverResult solve(const LinearSystem& system) const;

  private:
    SolverSpec spec_;
};

}  // namespace neon
