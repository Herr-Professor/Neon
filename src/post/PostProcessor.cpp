#include "neon/PostProcessor.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace neon {
namespace {

double safeRatio(const double numerator, const double denominator) {
    return denominator > 1.0e-20 ? numerator / denominator : 0.0;
}

Complex safeComplexRatio(const Complex numerator, const Complex denominator) {
    return std::abs(denominator) > 1.0e-12 ? numerator / denominator : Complex(0.0, 0.0);
}

Complex lineAverage(const std::vector<LineSample>& samples, const Complex LineSample::*member) {
    if (samples.empty()) {
        return Complex(0.0, 0.0);
    }
    Complex total(0.0, 0.0);
    for (const auto& sample : samples) {
        total += sample.*member;
    }
    return total / static_cast<double>(samples.size());
}

}  // namespace

PostProcessor::PostProcessor(
    const Grid2D& grid,
    const PhysicsSpec& physics,
    const MonitorSpec& monitors,
    const double incident_angle_deg
)
    : grid_(grid),
      physics_(physics),
      monitors_(monitors),
      incident_angle_deg_(incident_angle_deg) {}

PostProcessResult PostProcessor::analyze(const VectorXcd& field) const {
    PostProcessResult result;
    result.field_real.resize(grid_.ny(), grid_.nx());
    result.field_imag.resize(grid_.ny(), grid_.nx());
    result.intensity.resize(grid_.ny(), grid_.nx());
    result.x_coordinates.reserve(static_cast<std::size_t>(grid_.nx()));
    result.y_coordinates.reserve(static_cast<std::size_t>(grid_.ny()));

    double intensity_sum = 0.0;
    double intensity_max = 0.0;

    for (int i = 0; i < grid_.nx(); ++i) {
        result.x_coordinates.push_back(grid_.x(i));
    }
    for (int j = 0; j < grid_.ny(); ++j) {
        result.y_coordinates.push_back(grid_.y(j));
    }

    for (int j = 0; j < grid_.ny(); ++j) {
        for (int i = 0; i < grid_.nx(); ++i) {
            const Complex value = field(grid_.index(i, j));
            const double local_intensity = std::norm(value);
            result.field_real(j, i) = std::real(value);
            result.field_imag(j, i) = std::imag(value);
            result.intensity(j, i) = local_intensity;
            intensity_sum += local_intensity;
            intensity_max = std::max(intensity_max, local_intensity);
        }
    }

    const Complex k_background =
        (2.0 * kPi / physics_.wavelength) * std::sqrt(physics_.background_permittivity);
    // Longitudinal (x) component of the propagation wavenumber; the decomposition
    // E = E+ + E- with dE/dx = i k_x (E+ - E-) is exact only for waves whose
    // x-wavenumber equals k_x. For oblique incidence k_x = k cos(theta).
    // The derivative is a central difference, whose exact eigen-wavenumber on a
    // grid plane wave e^{i kx x} is sin(kx dx)/dx; using this effective wavenumber
    // makes the decomposition exact for discrete plane waves (removes the
    // O((k dx)^2) sinc factor).
    const double theta = incident_angle_deg_ * kPi / 180.0;
    const Complex k_longitudinal = k_background * std::cos(theta);
    // Longitudinal (x) component of the propagation wavenumber; the
    // decomposition E = E+ + E- with dE/dx = i k_x (E+ - E-) uses the central
    // difference, whose eigen-wavenumber for the continuous wave e^{i kx x} is
    // sin(kx dx)/dx. This keeps the O((k dx)^2) near-field bias of the
    // forward/backward split ~1e-3 on the resolved grids, well below the
    // measured PML reflections it is used to bound; matching to the discrete
    // mode wavenumber asin(k dx/2) instead leaves a larger pure sinc bias.
    const Complex k_discrete =
        std::sin(k_longitudinal * grid_.dx()) / grid_.dx();
    const int center_j = grid_.ny() / 2;
    result.centerline.reserve(static_cast<std::size_t>(grid_.nx()));
    for (int i = 0; i < grid_.nx(); ++i) {
        LineSample sample = buildLineSample(field, i, center_j, k_discrete);
        sample.position = grid_.x(i);
        result.centerline.push_back(sample);
    }

    if (monitors_.enabled) {
        const int y_min = std::max(0, monitors_.y_min_index);
        const int y_max = std::min(grid_.ny() - 1, monitors_.y_max_index);

        result.left_monitor.reserve(static_cast<std::size_t>(std::max(0, y_max - y_min + 1)));
        result.right_monitor.reserve(static_cast<std::size_t>(std::max(0, y_max - y_min + 1)));

        for (int j = y_min; j <= y_max; ++j) {
            LineSample left = buildLineSample(field, monitors_.left_x_index, j, k_discrete);
            left.position = grid_.y(j);
            result.left_monitor.push_back(left);

            LineSample right = buildLineSample(field, monitors_.right_x_index, j, k_discrete);
            right.position = grid_.y(j);
            result.right_monitor.push_back(right);
        }

        result.metrics.forward_amplitude_left =
            lineAverage(result.left_monitor, &LineSample::forward_amplitude);
        result.metrics.backward_amplitude_left =
            lineAverage(result.left_monitor, &LineSample::backward_amplitude);
        result.metrics.forward_amplitude_right =
            lineAverage(result.right_monitor, &LineSample::forward_amplitude);
        result.metrics.backward_amplitude_right =
            lineAverage(result.right_monitor, &LineSample::backward_amplitude);

        const auto integrate_flux = [this](const std::vector<LineSample>& samples, const bool forward) {
            double total = 0.0;
            for (const auto& sample : samples) {
                total += (forward ? sample.forward_flux : sample.backward_flux) * grid_.dy();
            }
            return total;
        };

        result.metrics.total_forward_flux_left = integrate_flux(result.left_monitor, true);
        result.metrics.total_backward_flux_left = integrate_flux(result.left_monitor, false);
        result.metrics.total_forward_flux_right = integrate_flux(result.right_monitor, true);
        result.metrics.total_backward_flux_right = integrate_flux(result.right_monitor, false);
        result.metrics.net_flux_left =
            result.metrics.total_forward_flux_left - result.metrics.total_backward_flux_left;
        result.metrics.net_flux_right =
            result.metrics.total_forward_flux_right - result.metrics.total_backward_flux_right;
        result.metrics.transmission_proxy = result.metrics.total_forward_flux_right;
        result.metrics.reflection_proxy = result.metrics.total_backward_flux_left;
        result.metrics.benchmark_proxy_total =
            result.metrics.transmission_proxy + result.metrics.reflection_proxy;
        result.metrics.benchmark_normalized_transmission = safeRatio(
            result.metrics.transmission_proxy,
            result.metrics.benchmark_proxy_total
        );
        result.metrics.benchmark_normalized_reflection = safeRatio(
            result.metrics.reflection_proxy,
            result.metrics.benchmark_proxy_total
        );
        result.metrics.left_reflection_ratio = safeRatio(
            result.metrics.total_backward_flux_left,
            result.metrics.total_forward_flux_left
        );
        result.metrics.right_backscatter_ratio = safeRatio(
            result.metrics.total_backward_flux_right,
            result.metrics.total_forward_flux_right
        );
    }

    result.metrics.max_intensity = intensity_max;
    result.metrics.mean_intensity = intensity_sum / static_cast<double>(grid_.numPoints());

    return result;
}

LineSample PostProcessor::buildLineSample(
    const VectorXcd& field,
    const int i,
    const int j,
    const Complex longitudinal_wavenumber
) const {
    const Complex value = field(grid_.index(i, j));
    const Complex d_dx = derivativeX(field, i, j);

    LineSample sample;
    sample.real_part = std::real(value);
    sample.imag_part = std::imag(value);
    sample.intensity = std::norm(value);
    sample.phase = std::arg(value);

    if (std::abs(longitudinal_wavenumber) > 1.0e-12) {
        const Complex forward = 0.5 * (value - Complex(0.0, 1.0) * d_dx / longitudinal_wavenumber);
        const Complex backward = 0.5 * (value + Complex(0.0, 1.0) * d_dx / longitudinal_wavenumber);
        const double flux_scale = std::max(0.0, std::real(longitudinal_wavenumber));
        sample.forward_flux = flux_scale * std::norm(forward);
        sample.backward_flux = flux_scale * std::norm(backward);
        sample.forward_amplitude = forward;
        sample.backward_amplitude = backward;
    }

    return sample;
}

void PostProcessor::combineWithReference(
    PostProcessResult& structure_result,
    const PostProcessResult& reference_result
) const {
    SummaryMetrics& metrics = structure_result.metrics;
    const SummaryMetrics& reference = reference_result.metrics;

    const Complex incident_right = reference.forward_amplitude_right;
    const Complex incident_left = reference.forward_amplitude_left;
    // The line source emits plane waves in both directions, so the left monitor
    // always contains the source's own left-going emission in addition to the
    // wave reflected by the structure. The reference run measures exactly that
    // background emission (nothing reflects back to the left monitor there),
    // so the true reflected wave is the difference: backward - backward_ref.
    const Complex reflected_left =
        metrics.backward_amplitude_left - reference.backward_amplitude_left;

    if (std::abs(incident_right) > 1.0e-12 && std::abs(incident_left) > 1.0e-12) {
        metrics.reference_transmission_coefficient =
            safeComplexRatio(metrics.forward_amplitude_right, incident_right);
        metrics.reference_reflection_coefficient =
            safeComplexRatio(reflected_left, incident_left);
        metrics.transmission = std::norm(metrics.reference_transmission_coefficient);
        metrics.reflection = std::norm(metrics.reference_reflection_coefficient);
        metrics.energy_closure_error = 1.0 - metrics.transmission - metrics.reflection;
        metrics.absorption = metrics.energy_closure_error;
        metrics.has_reference_observables = true;
    }
}

Complex PostProcessor::derivativeX(const VectorXcd& field, const int i, const int j) const {
    if (i <= 0) {
        return (field(grid_.index(i + 1, j)) - field(grid_.index(i, j))) / grid_.dx();
    }
    if (i >= grid_.nx() - 1) {
        return (field(grid_.index(i, j)) - field(grid_.index(i - 1, j))) / grid_.dx();
    }
    return (field(grid_.index(i + 1, j)) - field(grid_.index(i - 1, j))) / (2.0 * grid_.dx());
}

}  // namespace neon
