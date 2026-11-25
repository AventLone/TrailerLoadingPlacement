#include "free_space_detection/estimator/parallel_plane.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <vector>
#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>
#include <pcl/common/centroid.h>
#include <pcl/console/print.h>
#include <pcl/segmentation/sac_segmentation.h>

#include "free_space_detection/estimator/common.h"
#include "free_space_detection/tools/feature_detect_3d.h"
#include "free_space_detection/tools/filter_3d.h"

namespace estimator
{
static bool detectPairedEdges(const cv::Mat& binary, std::array<cv::Vec4f, 2>& edges)
{
    if (binary.empty() || binary.type() != CV_8UC1)
    {
        return false;
    }

    std::vector<cv::Vec2f> lines;
    cv::HoughLines(binary, lines, 1.0, CV_PI / 720, std::max(20, binary.cols / 8));

    std::vector<cv::Point> pixels;
    cv::findNonZero(binary, pixels);

    struct Candidate
    {
        float y;
        cv::Vec4f line;
    };

    std::vector<Candidate> candidates;

    for (const auto& line : lines)
    {
        const float rho = line[0];
        const float theta = line[1];

        // 仅保留接近水平方向的直线
        if (std::abs(theta - CV_PI / 2) > CV_PI / 9)
        {
            continue;
        }

        const float c = std::cos(theta);
        const float s = std::sin(theta);

        std::vector<cv::Point2f> support;
        float xmin = binary.cols;
        float xmax = 0;

        // 收集直线附近的像素
        for (const auto& p : pixels)
        {
            const float dist = std::abs(p.x * c + p.y * s - rho);

            if (dist > 2.5f)
            {
                continue;
            }

            support.emplace_back(p);
            xmin = std::min(xmin, static_cast<float>(p.x));
            xmax = std::max(xmax, static_cast<float>(p.x));
        }

        // 排除较短的干扰线
        if (support.size() < 30 || xmax - xmin < binary.cols * 0.5f)
        {
            continue;
        }

        // 鲁棒直线拟合
        cv::Vec4f fit;
        cv::fitLine(support, fit, cv::DIST_HUBER, 0, 0.01, 0.01);

        const float vx = fit[0];
        const float vy = fit[1];
        const float x0 = fit[2];
        const float y0 = fit[3];

        if (std::abs(vx) < 0.5f)
        {
            continue;
        }

        auto getY = [&](const float x)
        {
            return y0 + (x - x0) * vy / vx;
        };

        const float ymid = getY(binary.cols * 0.5f);

        // 去除同一条边缘附近的重复检测
        bool duplicate = false;
        for (const auto& candidate : candidates)
        {
            if (std::abs(candidate.y - ymid) < binary.rows * 0.18f)
            {
                duplicate = true;
                break;
            }
        }

        if (duplicate)
        {
            continue;
        }

        candidates.push_back({ymid, cv::Vec4f(xmin, getY(xmin), xmax, getY(xmax))});

        if (candidates.size() == 2)
        {
            break;
        }
    }

    if (candidates.size() != 2)
    {
        return false;
    }

    // 按上下位置排序
    std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b)
        {
            return a.y < b.y;
        });

    edges[0] = candidates[0].line; // 上边缘
    edges[1] = candidates[1].line; // 下边缘

    return true;
}

namespace
{
bool reportFailure(std::string* reason, std::string message)
{
    if (reason)
    {
        *reason = std::move(message);
    }
    else
    {
        PCL_WARN("%s\n", message.c_str());
    }
    return false;
}
}

ParallelPlanePair::ParallelPlanePair(const Config& config) : mProjector(View::TOP, RESOLUTION), mConfig(config)
{
    const auto valid_range = [](const std::pair<float, float>& range)
    {
        return std::isfinite(range.first) && range.first >= 0.0f && range.second >= range.first;
    };
    if (!valid_range(config.length_range) || !valid_range(config.distance_range))
    {
        throw std::invalid_argument("Wall length and separation ranges must be ordered and non-negative");
    }
}

bool ParallelPlanePair::detect(const RawCloud::Ptr& cloud,  feature3d::BBox& bbox, cv::Mat* debug_img, std::string* failure_reason)
{
    if (failure_reason)
    {
        failure_reason->clear();
    }
    mProjector.setCloud(cloud);
    const cv::Mat img = mProjector.projection();
    if (img.empty())
    {
        return reportFailure(failure_reason, std::format("Trailer side-wall projection is empty ({} input points)", cloud->size()));
    }
    if (debug_img)
    {
        cv::cvtColor(img, *debug_img, cv::COLOR_GRAY2BGR);
    }

    std::array<cv::Vec4f, 2> side_lines;
    if (!detectPairedEdges(img, side_lines))
    {
        return false;
    }

    if (debug_img)
    {
        const std::array colors{cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0)};
        for (std::size_t i = 0; i < side_lines.size(); ++i)
        {
            const auto& line = side_lines[i];
            cv::line(*debug_img, cv::Point(cvRound(line[0]), cvRound(line[1])), cv::Point(cvRound(line[2]), cvRound(line[3])),
                     colors[i], 2, cv::LINE_AA);
        }
    }

    std::array<cv::Mat, 2> side_masks;
    for (std::size_t i = 0; i < side_masks.size(); ++i)
    {
        side_masks[i] = cv::Mat::zeros(img.size(), CV_8UC1);
        const auto& line = side_lines[i];
        const float slope = (line[3] - line[1]) / (line[2] - line[0]);
        cv::Point mask_start(0, cvRound(line[1] - slope * line[0]));
        cv::Point mask_end(img.cols - 1, cvRound(line[1]) + slope * (img.cols - 1 - line[0]));
        if (cv::clipLine(img.size(), mask_start, mask_end))
        {
            cv::line(side_masks[i], mask_start, mask_end, cv::Scalar(255), 5, cv::LINE_AA);
        }
    }

    /* Get 2 side wall point cloud */
    RawCloud side_wall_1 = mProjector.extractCloud(side_masks[0]);
    RawCloud side_wall_2 = mProjector.extractCloud(side_masks[1]);

    const auto refine_wall = [failure_reason](const RawCloud& wall_cloud, RawCloud& refined_cloud, const int wall_number)
        {
            constexpr std::size_t min_inliers = 10;
            if (wall_cloud.size() < min_inliers)
            {
                return reportFailure(failure_reason, std::format("Trailer side wall {}: back-projection returned {} points (need {})",
                    wall_number, wall_cloud.size(), min_inliers));
            }

            pcl::SACSegmentation<pcl::PointXYZ> seg;
            seg.setOptimizeCoefficients(true);
            seg.setModelType(pcl::SACMODEL_PARALLEL_PLANE);
            seg.setMethodType(pcl::SAC_RANSAC);
            seg.setMaxIterations(1000);
            seg.setDistanceThreshold(0.04);
            seg.setAxis(Eigen::Vector3f(0.0f, 0.0f, 1.0f));
            seg.setEpsAngle(10.0 * CV_PI / 180.0);
            seg.setInputCloud(wall_cloud.makeShared());
            pcl::PointIndices inliers;
            pcl::ModelCoefficients coefficients;
            seg.segment(inliers, coefficients);
            if (inliers.indices.size() < min_inliers || coefficients.values.size() != 4)
            {
                return reportFailure(failure_reason, std::format(
                    "Trailer side wall {}: RANSAC produced {} inliers from {} points (need {}) and {} plane coefficients (need 4)",
                    wall_number, inliers.indices.size(), wall_cloud.size(), min_inliers, coefficients.values.size()));
            }
            feature3d::getCloud(wall_cloud, refined_cloud, inliers.indices);
            return true;
        };

    /* Get 2 refined side wall point cloud */
    pcl::PointCloud<pcl::PointXYZ> refined_side_wall_1, refined_side_wall_2;
    if (!refine_wall(side_wall_1, refined_side_wall_1, 1) || !refine_wall(side_wall_2, refined_side_wall_2, 2))
    {
        return false;
    }

    Eigen::Vector4f side_wall_1_plane, side_wall_2_plane;
    try
    {
        side_wall_1_plane = feature3d::fitPlaneByPCA(refined_side_wall_1, feature3d::AxisZ);
        side_wall_2_plane = feature3d::fitPlaneByPCA(refined_side_wall_2, feature3d::AxisZ);
    }
    catch (const std::invalid_argument& error)
    {
        return reportFailure(failure_reason, std::format("Trailer side-wall PCA failed: {}", error.what()));
    }

    if (side_wall_1_plane.head<3>().dot(side_wall_2_plane.head<3>()) < 0.0f)
    {
        side_wall_2_plane = -side_wall_2_plane;
    }
    Eigen::Vector4f mid_plane = 0.5f * (side_wall_1_plane + side_wall_2_plane);
    if (mid_plane[1] < 0.0f)
    {
        mid_plane = -mid_plane;
    }
    const float angle = std::atan2(-mid_plane[0], mid_plane[1]);

    const Eigen::Vector2f forward(std::cos(angle), std::sin(angle));
    const Eigen::Vector2f lateral(-forward.y(), forward.x());

    struct WallProjections
    {
        float back = std::numeric_limits<float>::infinity();
        float front = -std::numeric_limits<float>::infinity();
        std::vector<float> across;
    };
    const auto projectWall = [&](const RawCloud& wall)
        {
            WallProjections result;
            result.across.reserve(wall.size());
            for (const auto& p : wall)
            {
                const Eigen::Vector2f xy(p.x, p.y);
                const float along = forward.dot(xy);
                const float across = lateral.dot(xy);
                if (std::isfinite(along) && std::isfinite(across))
                {
                    result.back = std::min(result.back, along);
                    result.front = std::max(result.front, along);
                    result.across.push_back(across);
                }
            }
            return result;
        };

    auto wall_1 = projectWall(refined_side_wall_1);
    auto wall_2 = projectWall(refined_side_wall_2);
    const float front_s = std::min(wall_1.front, wall_2.front);
    const float rear_hint = std::max(wall_1.back, wall_2.back);
    if (wall_1.across.empty() || wall_2.across.empty() || front_s <= rear_hint)
    {
        return reportFailure(failure_reason, "Trailer side walls have no common longitudinal span");
    }

    if (quantile(wall_1.across, 0.5) > quantile(wall_2.across, 0.5))
    {
        std::swap(wall_1.across, wall_2.across);
    }
    const float min_y = quantile(std::move(wall_1.across), 0.9);
    const float max_y = quantile(std::move(wall_2.across), 0.1);
    const float width = max_y - min_y;
    if (!std::isfinite(width) || width <= 0.0f)
    {
        return reportFailure(failure_reason, std::format("Trailer side-wall quantiles overlap: [{:.3f}, {:.3f}] m", min_y, max_y));
    }

    // Near the rear ends of the side walls, sample across the interior without fitting away corrugations.
    constexpr float rear_search_depth = 0.35f;
    constexpr float side_trim_fraction = 0.1f;
    const float sample_min_y = min_y + side_trim_fraction * width;
    const float sample_max_y = max_y - side_trim_fraction * width;
    std::array<std::size_t, 4> rear_bins{};
    std::vector<float> rear_samples;
    for (const auto& p : *cloud)
    {
        const Eigen::Vector2f xy(p.x, p.y);
        const float along = forward.dot(xy);
        const float across = lateral.dot(xy);
        if (std::abs(along - rear_hint) <= rear_search_depth && along < front_s &&
            across >= sample_min_y && across < sample_max_y)
        {
            const float fraction = (across - sample_min_y) / (sample_max_y - sample_min_y);
            const auto bin = std::min(static_cast<std::size_t>(fraction * rear_bins.size()), rear_bins.size() - 1);
            ++rear_bins[bin];
            rear_samples.push_back(along);
        }
    }
    if (rear_samples.size() < 10 || std::ranges::count_if(rear_bins, [](auto count) { return count >= 3; }) < 3)
    {
        return reportFailure(failure_reason, std::format(
            "Insufficient rear-wall coverage near X={:.3f} m ({} samples)", rear_hint, rear_samples.size()));
    }
    const float min_x = quantile(std::move(rear_samples), 0.9);
    const float length = front_s - min_x;
    const Eigen::Vector2f front_xy = front_s * forward + (0.5f * (min_y + max_y)) * lateral;

    const auto [min_z, max_z] = filter3d::getRange(*cloud);
    const Eigen::Vector3f dimensions(length, width, max_z - min_z);
    const Eigen::Vector3f front_center(front_xy.x(), front_xy.y(), min_z + 0.5f * dimensions.z());
    if (!front_center.allFinite() || !dimensions.allFinite() || (dimensions.array() <= 0.0f).any())
    {
        return reportFailure(failure_reason, std::format(
            "Invalid trailer BBox: center=({:.3f}, {:.3f}, {:.3f}) m; length={:.3f}, width={:.3f}, height={:.3f} m",
            front_center.x(), front_center.y(), front_center.z(), dimensions.x(), dimensions.y(), dimensions.z()));
    }

    bbox = {front_center, dimensions, angle};

    return true;
}
}