#include "neon/HelmholtzAssembler.hpp"

#include <vector>

#include <Eigen/SparseCore>

namespace neon {

LinearSystem HelmholtzAssembler::assemble(
    const Grid2D& grid,
    const MaterialMap& materials,
    const AbsorberProfile& absorber_profile,
    const SourceModel& source,
    const PhysicsSpec& physics
) const {
    const Eigen::Index n = static_cast<Eigen::Index>(grid.numPoints());
    VectorXcd rhs(n);
    rhs.setZero();
    source.addToRhs(grid, physics.background_permittivity, physics.wavelength, rhs);

    std::vector<Eigen::Triplet<Complex>> triplets;
    triplets.reserve(static_cast<std::size_t>(n) * 5);

    const double inv_dx2 = 1.0 / (grid.dx() * grid.dx());
    const double inv_dy2 = 1.0 / (grid.dy() * grid.dy());
    const double k0 = 2.0 * kPi / physics.wavelength;

    for (int j = 0; j < grid.ny(); ++j) {
        for (int i = 0; i < grid.nx(); ++i) {
            const int row = grid.index(i, j);

            if (grid.isBoundary(i, j)) {
                triplets.emplace_back(row, row, Complex(1.0, 0.0));
                rhs(row) = Complex(0.0, 0.0);
                continue;
            }

            // In the periodic-y ring the top row is the duplicate of row 0
            // (the seam is between rows 0 and ny-2, so row ny-1 coincides
            // with row 0); constrain u(ny-1) = u(0).
            if (grid.periodicY() && j == grid.ny() - 1) {
                triplets.emplace_back(row, row, Complex(1.0, 0.0));
                triplets.emplace_back(row, grid.index(i, 0), Complex(-1.0, 0.0));
                rhs(row) = Complex(0.0, 0.0);
                continue;
            }

            const Complex sx_center = absorber_profile.sx_center[static_cast<std::size_t>(i)];
            const Complex sy_center = absorber_profile.sy_center[static_cast<std::size_t>(j)];
            const Complex sx_minus = absorber_profile.sx_half[static_cast<std::size_t>(i - 1)];
            const Complex sx_plus = absorber_profile.sx_half[static_cast<std::size_t>(i)];

            const int j_minus = grid.neighborY(j, -1);
            const int j_plus = grid.neighborY(j, +1);
            // The dual-edge index between rows a and b: edge e sits between
            // rows e and e+1, and the periodic seam edge (between row ny-2 and
            // row 0) is the edge above row ny-2, i.e. index ny-2.
            const auto edge_index = [&grid](const int a, const int b) {
                return a + 1 == b ? a : grid.ny() - 2;
            };
            const Complex sy_minus =
                absorber_profile.sy_half[static_cast<std::size_t>(edge_index(j_minus, j))];
            const Complex sy_plus =
                absorber_profile.sy_half[static_cast<std::size_t>(edge_index(j, j_plus))];

            const Complex ax_minus = sy_center / sx_minus;
            const Complex ax_plus = sy_center / sx_plus;
            const Complex ay_minus = sx_center / sy_minus;
            const Complex ay_plus = sx_center / sy_plus;
            const Complex volume_scale = sx_center * sy_center;

            const Complex diagonal =
                -(ax_minus + ax_plus) * inv_dx2 - (ay_minus + ay_plus) * inv_dy2 +
                (k0 * k0) * materials.at(i, j) * volume_scale;

            const int k_minus = grid.index(i, j_minus);
            const int k_plus = grid.index(i, j_plus);

            triplets.emplace_back(row, row, diagonal);
            triplets.emplace_back(row, grid.index(i - 1, j), ax_minus * inv_dx2);
            triplets.emplace_back(row, grid.index(i + 1, j), ax_plus * inv_dx2);
            triplets.emplace_back(row, k_minus, ay_minus * inv_dy2);
            triplets.emplace_back(row, k_plus, ay_plus * inv_dy2);
            rhs(row) *= volume_scale;
        }
    }

    SparseMatrixXcd matrix(n, n);
    matrix.setFromTriplets(triplets.begin(), triplets.end());

    return {.matrix = std::move(matrix), .rhs = std::move(rhs)};
}

}  // namespace neon
