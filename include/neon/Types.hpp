#pragma once

#include <complex>

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace neon {

using Complex = std::complex<double>;
using SparseMatrixXcd = Eigen::SparseMatrix<Complex>;
using VectorXcd = Eigen::VectorXcd;

constexpr double kPi = 3.14159265358979323846264338327950288;

}  // namespace neon

