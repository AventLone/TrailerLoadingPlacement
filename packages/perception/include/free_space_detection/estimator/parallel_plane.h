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
    // Selects a pair in the top-view image before back-projecting the two walls for fitting.
    // Returns original wall inliers and a BBox in the input frame.
    // Its front face is at the +X-facing end of the walls' common span.
    // Height is estimated from the supplied cloud's Z range.
    // If requested, debug_img shows the top view with red candidates and any selected pair in green.
    // On failure, returns false without modifying either output.
    // When supplied, failure_reason receives the diagnostic on failure and is cleared on success.
    bool detect(const RawCloud::Ptr& cloud, RawCloud& parallel_planes_cloud, feature3d::BBox& bbox,
                cv::Mat* debug_img = nullptr, std::string* failure_reason = nullptr);

private:
    OrthographicProjector<pcl::PointXYZ> mProjector;

    Config mConfig;
};
}