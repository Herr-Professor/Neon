#include "neon/LinearSolver.hpp"

#include <stdexcept>

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseLU>

namespace neon {
namespace {

SolverResult solveWithSparseLu(const LinearSystem& system, SolverReport report) {
    Eigen::SparseLU<SparseMatrixXcd, Eigen::COLAMDOrdering<int>> solver;
    solver.analyzePattern(system.matrix);
    solver.factorize(system.matrix);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU factorization failed.");
    }

    SolverResult result;
    result.solution = solver.solve(system.rhs);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed.");
    }

    report.used_solver = "sparse_lu";
    report.iterations = 1;
    report.estimated_error = 0.0;
    result.report = std::move(report);
    return result;
}

}  // namespace

LinearSolver::LinearSolver(SolverSpec spec) : spec_(std::move(spec)) {}

SolverResult LinearSolver::solve(const LinearSystem& system) const {
    SolverReport report;
    report.requested_solver = solverTypeToString(spec_.type);
    report.used_solver = report.requested_solver;

    if (spec_.type == SolverType::SparseLU) {
        return solveWithSparseLu(system, report);
    }

    try {
        Eigen::BiCGSTAB<SparseMatrixXcd, Eigen::IncompleteLUT<Complex>> solver;
        solver.setTolerance(spec_.tolerance);
        solver.setMaxIterations(spec_.max_iterations);
        solver.compute(system.matrix);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("BiCGSTAB setup failed.");
        }

        SolverResult result;
        result.solution = solver.solve(system.rhs);
        report.iterations = solver.iterations();
        report.estimated_error = solver.error();
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("BiCGSTAB solve failed.");
        }

        result.report = std::move(report);
        return result;
    } catch (const std::exception&) {
        if (!spec_.allow_fallback_to_sparse_lu) {
            throw;
        }

        report.fallback_used = true;
        return solveWithSparseLu(system, report);
    }
}

}  // namespace neon
