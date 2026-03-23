#pragma once

#include <vector>

#include <Eigen/Core>

#include "neon/Config.hpp"
#include "neon/Grid2D.hpp"
#include "neon/Types.hpp"

namespace neon {

struct LineSample {
    double position{0.0};
    double real_part{0.0};
    double imag_part{0.0};
    double intensity{0.0};
    double phase{0.0};
    double forward_flux{0.0};
    double backward_flux{0.0};
};

struct SummaryMetrics {
    double max_intensity{0.0};
    double mean_intensity{0.0};
    double total_forward_flux_left{0.0};
    double total_backward_flux_left{0.0};
    double total_forward_flux_right{0.0};
    double total_backward_flux_right{0.0};
    double net_flux_left{0.0};
    double net_flux_right{0.0};
    double transmission_proxy{0.0};
    double reflection_proxy{0.0};
    double benchmark_proxy_total{0.0};
    double benchmark_normalized_transmission{0.0};
    double benchmark_normalized_reflection{0.0};
    double left_reflection_ratio{0.0};
    double right_backscatter_ratio{0.0};
};

struct PostProcessResult {
    Eigen::MatrixXd field_real;
    Eigen::MatrixXd field_imag;
    Eigen::MatrixXd intensity;
    std::vector<double> x_coordinates;
    std::vector<double> y_coordinates;
    std::vector<LineSample> centerline;
    std::vector<LineSample> left_monitor;
    std::vector<LineSample> right_monitor;
    SummaryMetrics metrics;
};

class PostProcessor {
  public:
    PostProcessor(const Grid2D& grid, const PhysicsSpec& physics, const MonitorSpec& monitors);

    [[nodiscard]] PostProcessResult analyze(const VectorXcd& field) const;

  private:
    [[nodiscard]] LineSample buildLineSample(
        const VectorXcd& field,
        int i,
        int j,
        Complex longitudinal_wavenumber
    ) const;

    [[nodiscard]] Complex derivativeX(const VectorXcd& field, int i, int j) const;

    Grid2D grid_;
    PhysicsSpec physics_;
    MonitorSpec monitors_;
};

}  // namespace neon
