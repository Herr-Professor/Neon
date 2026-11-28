#include "neon/SourceModel.hpp"

#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace neon {
namespace {

class PlaneWaveLineSource final : public SourceModel {
  public:
    explicit PlaneWaveLineSource(SourceSpec spec) : spec_(std::move(spec)) {}

    void addToRhs(
        const Grid2D& grid,
        const Complex background_permittivity,
        const double wavelength,
        VectorXcd& rhs
    ) const override {
        if (spec_.x_index <= 0 || spec_.x_index >= grid.nx() - 1) {
            throw std::runtime_error("Plane-wave line source x_index must be inside the domain.");
        }

        // With periodic-y boundaries the unique ring rows are 0..ny-2 (row
        // ny-1 is the duplicate of row 0), so the line source may start at
        // row 0; without periodicity rows 0/ny-1 are Dirichlet walls whose
        // rhs entries would be discarded, so the source stays on the interior.
        const int y_min =
            grid.periodicY() ? std::max(0, spec_.y_min_index) : std::max(1, spec_.y_min_index);
        const int y_max = std::min(grid.ny() - 2, spec_.y_max_index);
        const double theta = spec_.incident_angle_deg * kPi / 180.0;
        const Complex k_background =
            (2.0 * kPi / wavelength) * std::sqrt(background_permittivity);

        for (int j = y_min; j <= y_max; ++j) {
            const double x = grid.x(spec_.x_index);
            const double y = grid.y(j);
            const double projection =
                (x - spec_.phase_origin_x) * std::cos(theta) +
                (y - spec_.phase_origin_y) * std::sin(theta);
            rhs(grid.index(spec_.x_index, j)) +=
                spec_.amplitude * std::exp(Complex(0.0, 1.0) * k_background * projection);
        }
    }

    [[nodiscard]] std::string description() const override {
        std::ostringstream buffer;
        buffer << "plane_wave_line(x_index=" << spec_.x_index << ", angle_deg="
               << spec_.incident_angle_deg << ")";
        return buffer.str();
    }

  private:
    SourceSpec spec_;
};

class PointSource final : public SourceModel {
  public:
    explicit PointSource(SourceSpec spec) : spec_(std::move(spec)) {}

    void addToRhs(
        const Grid2D& grid,
        const Complex /*background_permittivity*/,
        const double /*wavelength*/,
        VectorXcd& rhs
    ) const override {
        if (!grid.isValid(spec_.i_index, spec_.j_index)) {
            throw std::runtime_error("Point source index is outside the domain.");
        }

        const double sigma = spec_.gaussian_width_cells;
        if (sigma <= 0.0) {
            rhs(grid.index(spec_.i_index, spec_.j_index)) += spec_.amplitude;
            return;
        }

        const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
        for (int j = std::max(1, spec_.j_index - radius); j <= std::min(grid.ny() - 2, spec_.j_index + radius); ++j) {
            for (int i = std::max(1, spec_.i_index - radius); i <= std::min(grid.nx() - 2, spec_.i_index + radius); ++i) {
                const double dx = static_cast<double>(i - spec_.i_index);
                const double dy = static_cast<double>(j - spec_.j_index);
                const double weight = std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
                rhs(grid.index(i, j)) += spec_.amplitude * weight;
            }
        }
    }

    [[nodiscard]] std::string description() const override {
        std::ostringstream buffer;
        buffer << "point(i=" << spec_.i_index << ", j=" << spec_.j_index << ")";
        return buffer.str();
    }

  private:
    SourceSpec spec_;
};

class ManufacturedSource final : public SourceModel {
  public:
    explicit ManufacturedSource(SourceSpec spec) : spec_(std::move(spec)) {}

    // Analytic field  E_mms = sin(pi*mx*x'/Lx) * sin(pi*my*y'/Ly)  vanishes on the
    // outermost grid ring, matching the homogeneous Dirichlet rows. The forcing is
    //   f = (k0^2 * eps_r - a^2 - b^2) * E_mms,  a = pi*mx/Lx, b = pi*my/Ly,
    // i.e. the exact Helmholtz residual (nabla^2 + k0^2 eps) E_mms. With absorber
    // mode "none" the numeric solution must converge to E_mms under refinement,
    // which tests the assembly and linear solver independently of the PML, the
    // monitor decomposition, and the physical sources.
    void addToRhs(
        const Grid2D& grid,
        const Complex background_permittivity,
        const double wavelength,
        VectorXcd& rhs
    ) const override {
        const double lx = static_cast<double>(grid.nx() - 1) * grid.dx();
        const double ly = static_cast<double>(grid.ny() - 1) * grid.dy();
        const double a = kPi * static_cast<double>(spec_.manufactured_mode_x) / lx;
        const double b = kPi * static_cast<double>(spec_.manufactured_mode_y) / ly;
        const Complex k0 = (2.0 * kPi / wavelength) * std::sqrt(background_permittivity);
        const Complex prefactor = k0 * k0 - Complex(a * a + b * b, 0.0);

        for (int j = 0; j < grid.ny(); ++j) {
            const double y_prime = grid.y(j) - grid.originY();
            for (int i = 0; i < grid.nx(); ++i) {
                const double x_prime = grid.x(i) - grid.originX();
                const Complex field =
                    std::sin(a * x_prime) * std::sin(b * y_prime) * spec_.amplitude;
                rhs(grid.index(i, j)) += prefactor * field;
            }
        }
    }

    [[nodiscard]] std::string description() const override {
        std::ostringstream buffer;
        buffer << "manufactured(mode_x=" << spec_.manufactured_mode_x
               << ", mode_y=" << spec_.manufactured_mode_y << ")";
        return buffer.str();
    }

  private:
    SourceSpec spec_;
};

}  // namespace

std::unique_ptr<SourceModel> makeSourceModel(const SourceSpec& spec) {
    switch (spec.type) {
        case SourceType::PlaneWaveLine:
            return std::make_unique<PlaneWaveLineSource>(spec);
        case SourceType::Point:
            return std::make_unique<PointSource>(spec);
        case SourceType::Manufactured:
            return std::make_unique<ManufacturedSource>(spec);
        default:
            throw std::runtime_error("Unsupported source type.");
    }
}

}  // namespace neon

