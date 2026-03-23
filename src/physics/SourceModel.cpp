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

        const int y_min = std::max(1, spec_.y_min_index);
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

}  // namespace

std::unique_ptr<SourceModel> makeSourceModel(const SourceSpec& spec) {
    switch (spec.type) {
        case SourceType::PlaneWaveLine:
            return std::make_unique<PlaneWaveLineSource>(spec);
        case SourceType::Point:
            return std::make_unique<PointSource>(spec);
        default:
            throw std::runtime_error("Unsupported source type.");
    }
}

}  // namespace neon

