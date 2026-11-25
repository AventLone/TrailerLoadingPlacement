#pragma once
#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include "free_space_detection/tools/OrthographicProjector.hpp"
#include "free_space_detection/types/common.hpp"

namespace estimator
{

class ParallelPlanePair
{
    static constexpr float RESOLUTION = 0.05f;

public:
    struct Config
    {
        // Allowed length of a detected segment and perpendicular separation, in meters.
        // A maximum of infinity leaves the upper bound open.
        std::pair<float, float> length_range = {2.0f, std::numeric_limits<float>::infinity()};
        std::pair<float, float> distance_range = {1.0f, 5.0f};
    };

    // Throws std::invalid_argument if either range is invalid.
    explicit ParallelPlanePair(const Config& config);

    // Expects a validated Z-up cloud and walls perpendicular to the ground.
    // Fits yaw from a pair of side walls selected in the top view.
    // Returns a BBox in the input frame with its front face at the +X-facing end of the common span.
    // In the yaw-aligned frame, its minimum X is the rear wall's P90; the minimum and maximum Y
    // are the low-Y side wall's P90 and the high-Y side wall's P10, respectively.
    // Height is estimated from the supplied cloud's Z range.
    // If requested, debug_img shows the two detected side-wall lines in the top view.
    // On failure, returns false without modifying bbox.
    // When supplied, failure_reason receives the diagnostic on failure and is cleared on success.
    bool detect(const RawCloud::Ptr& cloud, feature3d::BBox& bbox, cv::Mat* debug_img = nullptr, std::string* failure_reason = nullptr);

private:
    OrthographicProjector<pcl::PointXYZ> mProjector;

    Config mConfig;
};
}