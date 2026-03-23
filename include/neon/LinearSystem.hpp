#pragma once

#include "neon/Types.hpp"

namespace neon {

struct LinearSystem {
    SparseMatrixXcd matrix;
    VectorXcd rhs;
};

}  // namespace neon

