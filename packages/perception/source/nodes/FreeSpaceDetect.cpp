#include "free_space_detection/nodes/FreeSpaceDetect.h"
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <pcl/common/point_tests.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "free_space_detection/tools/feature_detect_2d.h"
#include "free_space_detection/tools/filter_2d.h"
#include "free_space_detection/tools/filter_3d.h"
#include "free_space_detection/tools/feature_detect_3d.h"
#include "free_space_detection/tools/OrthographicProjector.hpp"


void FreeSpaceDetect::workingLoop()
{
    constexpr std::string_view ns = "visualization";
    constexpr std::string_view FRAME_ID = "map";
    const auto LOAD_SIZE(Eigen::Vector3f(1.2f, 1.0f, 1.5f));

    free_space_detection::msg::PerceptionResult perception_result;
    std::size_t published_zone_count = 0;

    rclcpp::WallRate publish_rate(5.0);   // rclcpp::Rate publish_rate(5.0, this->get_clock());
    while (rclcpp::ok())
    {
        sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_msg;
        {
            std::unique_lock lock(mBufferMutex);
            mTriggerEvent.wait(lock, [this]() -> bool
                                     {
                                         return (mHasGoal && !mCloudBuffer.empty()) || mIsShutdown;
                                     });
            if (mIsShutdown)
            {
                break;
            }
            cloud_msg = std::move(mCloudBuffer.front());
            mCloudBuffer.pop();
        }

        perception_result.success = false;
        perception_result.header.stamp = cloud_msg->header.stamp;

        visualization_msgs::msg::MarkerArray visualization_msg;
        const auto deleteMarker = [&](const std::string_view marker_ns, const int id)
        {
            visualization_msgs::msg::Marker marker;
            marker.header.frame_id = FRAME_ID;
            marker.header.stamp = this->now();
            marker.ns = marker_ns;
            marker.id = id;
            marker.action = visualization_msgs::msg::Marker::DELETE;
            visualization_msg.markers.push_back(marker);
        };
        const auto removeUnusedZones = [&](const std::size_t count)
        {
            for (std::size_t i = count; i < published_zone_count; ++i)
            {
                deleteMarker(ns, static_cast<int>(i) + 10);
                deleteMarker("placement_centers", static_cast<int>(i) + 10);
                deleteMarker("placement_labels", static_cast<int>(i) + 10);
            }
            published_zone_count = count;
        };
        const auto clearTrailerPlan = [&]
        {
            mPlacementZones.clear();
            removeUnusedZones(0);
            deleteMarker(ns, 3);
            deleteMarker(ns, 4);
            deleteMarker("available_area", 0);
        };

        auto cloud = std::make_shared<RawCloud>();
        pcl::fromROSMsg(*cloud_msg, *cloud);

        constexpr feature3d::ROI trailer_roi{-20.0f, 3.0f, -3.0f, 3.0f, -1.0f, 5.0f};

        /* Visualize slot_space_roi */
        tf2::Quaternion tf_q;
        tf2::fromMsg(mGoalMsg.pose.orientation, tf_q); // Convert ROS msg → tf2 quaternion

        // 3. Convert quaternion to roll/pitch/yaw (Euler angles)
        double roll, pitch, yaw;
        tf2::Matrix3x3(tf_q).getRPY(roll, pitch, yaw); // Order: X(roll), Y(pitch), Z(yaw)
        Eigen::Isometry2f T_1(Eigen::Isometry2f::Identity()), T_2(Eigen::Isometry2f::Identity());
        T_1.rotate(yaw);
        T_1.pretranslate(Eigen::Vector2f(mGoalMsg.pose.position.x, mGoalMsg.pose.position.y));
        T_2.translate(Eigen::Vector2f(-0.5f * 17.0f, 0.0f));
        Eigen::Isometry2f T_3 = T_1 * T_2;
        const Eigen::Vector3d trailer_roi_position(T_3.translation()[0], T_3.translation()[1],
                                                   0.5f * (trailer_roi.min_z + trailer_roi.max_z));
        const Eigen::Vector3d trailer_roi_scale(trailer_roi.max_x - trailer_roi.min_x,
                                                trailer_roi.max_y - trailer_roi.min_y,
                                                trailer_roi.max_z - trailer_roi.min_z);
        const Eigen::Vector4d trailer_roi_color(0.8, 1.0, 0.8, 0.2);
        auto trailer_roi_marker = makeMarker(FRAME_ID, ns, 1, trailer_roi_position, tf_q, trailer_roi_scale, trailer_roi_color);
        visualization_msg.markers.push_back(trailer_roi_marker);

        Eigen::Isometry3f goal_pose;
        {
            Eigen::Isometry3d temp{};
            tf2::fromMsg(mGoalMsg.pose, temp);
            goal_pose = temp.cast<float>();
        }

        /*------ Stage 2. Slot pose estimate ------*/
        auto rough_trailer_cloud = std::make_shared<RawCloud>();
        filter3d::getCloud(*cloud, rough_trailer_cloud, nullptr, goal_pose, trailer_roi);

        if (rough_trailer_cloud->size() < 10)
        {
            RCLCPP_ERROR(get_logger(), "slot_space_cloud has too few points!");
            clearTrailerPlan();
            deleteMarker(ns, 2);
            mVisualizationPub->publish(visualization_msg);
            mResultPub->publish(perception_result);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        auto refined_trailer_cloud = std::make_shared<RawCloud>();
        feature3d::BBox trailer_bbox{};
        if (!locateTrailer(rough_trailer_cloud, trailer_bbox))
        {
            RCLCPP_ERROR(get_logger(), "Failed to locate the trailer!");
            clearTrailerPlan();
            deleteMarker(ns, 2);
            mVisualizationPub->publish(visualization_msg);
            mResultPub->publish(perception_result);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        visualization_msgs::msg::Marker trailer_bbox_marker = trailer_bbox.toMarker();
        trailer_bbox_marker.header.frame_id = FRAME_ID;
        trailer_bbox_marker.header.stamp = this->now();
        trailer_bbox_marker.ns = ns;
        trailer_bbox_marker.id = 2;
        trailer_bbox_marker.color.a = 0.3;
        trailer_bbox_marker.color.r = 0.9;
        trailer_bbox_marker.color.g = 0.9;
        trailer_bbox_marker.color.b = 0.9;
        visualization_msg.markers.push_back(trailer_bbox_marker);

        if (!refineTrailerBBox(*rough_trailer_cloud, trailer_bbox))
        {
            clearTrailerPlan();
            mResultPub->publish(perception_result);
            mVisualizationPub->publish(visualization_msg);
            publish_rate.sleep();
            continue;
        }

        auto inner_marker = trailer_bbox.toMarker();
        inner_marker.header = trailer_bbox_marker.header;
        inner_marker.ns = ns;
        inner_marker.id = 4;
        inner_marker.color.set__r(0.0f).set__g(0.75f).set__b(1.0f).set__a(0.35f);
        visualization_msg.markers.push_back(inner_marker);

        // The placement grid uses yaw-aligned coordinates without translating its origin.
        const Eigen::Rotation2Df trailer_rotation(trailer_bbox.yaw);
        const Eigen::Vector2f front_aligned = trailer_rotation.inverse() * trailer_bbox.position.head<2>();
        const Eigen::Vector3f trailer_pose(front_aligned.x(), front_aligned.y(), trailer_bbox.yaw);

        const Eigen::Vector3f& trailer_dimensions = trailer_bbox.dimensions;
        const auto rough_ramp_cloud = std::make_shared<RawCloud>();
        feature3d::ROI ramp_roi{};
        ramp_roi.min_x = trailer_pose.x();
        ramp_roi.min_x = trailer_pose.x() + 1.0f;
        ramp_roi.min_y = -0.5f * trailer_dimensions.y();
        ramp_roi.max_y = 0.5f * trailer_dimensions.y();
        ramp_roi.min_z = -1.0f;
        ramp_roi.max_z = 1.0f;
        filter3d::getCloud(*rough_trailer_cloud, rough_ramp_cloud, nullptr, ramp_roi);
        Eigen::Vector3f ramp_position;
        float ramp_tilt;
        Eigen::Vector2f ramp_size;
        if (estimateRampPose(rough_ramp_cloud, ramp_position, ramp_tilt, ramp_size))
        {
            tf2::Quaternion ramp_orientation;
            ramp_orientation.setRPY(0.0, -static_cast<double>(ramp_tilt), 0.0);
            const Eigen::Vector3d ramp_marker_position(ramp_position.x(), ramp_position.y(), ramp_position.z());
            const Eigen::Vector3d ramp_marker_scale(ramp_size.x(), ramp_size.y(), 0.04);
            const Eigen::Vector4d ramp_marker_color(0.1, 0.75, 1.0, 0.8);
            auto ramp_marker = makeMarker(FRAME_ID, ns, 3, ramp_marker_position, ramp_orientation, ramp_marker_scale, ramp_marker_color);
            visualization_msg.markers.push_back(ramp_marker);
        }
        else
        {
            RCLCPP_ERROR(get_logger(), "Failed to estimate pose of the ramp!");
        }

        if (trailer_dimensions.z() < LOAD_SIZE.z())
        {
            RCLCPP_WARN(get_logger(), "Load height %.2f m exceeds the trailer's inner height %.2f m",
                        LOAD_SIZE.z(), trailer_dimensions.z());
            mPlacementZones.clear();
        }
        else
        {
            planPlacementZone(trailer_pose, trailer_dimensions.head<2>() - Eigen::Vector2f(0.01f, 0.01f),
                              {LOAD_SIZE.x() + 0.01f, LOAD_SIZE.y() + 0.01f});
        }
        removeUnusedZones(mPlacementZones.size());

        tf2::Quaternion trailer_orientation;
        trailer_orientation.setRPY(0.0, 0.0, trailer_bbox.yaw);
        const float trailer_bbox_min_z = trailer_bbox.position.z() - 0.5f * trailer_bbox.dimensions.z();

        for (std::size_t index = 0; index < mPlacementZones.size(); ++index)
        {
            constexpr float placement_marker_height = 0.03f;
            const Eigen::Vector2f position_in_map = Eigen::Rotation2Df(trailer_pose.z()) * mPlacementZones[index];
            const Eigen::Vector3d placement_position(position_in_map.x(), position_in_map.y(), trailer_bbox_min_z + 0.2f);
            const Eigen::Vector3d placement_scale(LOAD_SIZE.x(), LOAD_SIZE.y(), placement_marker_height);
            std::mt19937 color_generator(index);
            std::uniform_real_distribution color_distribution(0.2f, 1.0f);
            const double red = color_distribution(color_generator);
            const double green = color_distribution(color_generator);
            const double blue = color_distribution(color_generator);
            const Eigen::Vector4d placement_color(red, green, blue, 0.55);
            auto placement_marker = makeMarker(FRAME_ID, ns, static_cast<int>(index) + 10, placement_position,
                                               trailer_orientation, placement_scale, placement_color);
            visualization_msg.markers.push_back(placement_marker);

            const Eigen::Vector3d center_scale(0.08, 0.08, 0.08);
            const Eigen::Vector4d center_color(1.0, 1.0, 1.0, 1.0);
            auto center_marker = makeMarker(FRAME_ID, "placement_centers", static_cast<int>(index) + 10,
                                            placement_position, trailer_orientation, center_scale, center_color,
                                            visualization_msgs::msg::Marker::SPHERE);
            center_marker.header.stamp = placement_marker.header.stamp;
            visualization_msg.markers.push_back(center_marker);

            Eigen::Vector3d label_position = placement_position;
            label_position.z() += 0.15;
            tf2::Quaternion label_orientation;
            label_orientation.setRPY(0.0, 0.0, 0.0);
            const Eigen::Vector3d label_scale(0.0, 0.0, 0.3);
            auto label_marker = makeMarker(FRAME_ID, "placement_labels", static_cast<int>(index) + 10,
                                           label_position, label_orientation, label_scale, center_color,
                                           visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
            label_marker.header.stamp = placement_marker.header.stamp;
            label_marker.text = std::to_string(index + 1);
            visualization_msg.markers.push_back(label_marker);
        }

        visualization_msgs::msg::Marker available_marker;
        available_marker.header.frame_id = FRAME_ID;
        available_marker.header.stamp = this->now();
        available_marker.ns = "available_area";
        available_marker.id = 0;
        available_marker.type = visualization_msgs::msg::Marker::CUBE;
        available_marker.action = visualization_msgs::msg::Marker::DELETE;
        if (!mPlacementZones.empty())
        {
            Eigen::Isometry3f align = Eigen::Isometry3f::Identity();
            align.rotate(Eigen::AngleAxisf(-trailer_bbox.yaw, Eigen::Vector3f::UnitZ()));
            // Keep a thin band below the estimated inner floor for the floor fitter.
            auto scan_box = trailer_bbox;
            scan_box.position.z() -= 0.02f;
            scan_box.dimensions.z() += 0.04f;
            pcl::transformPointCloud(scan_box.extractCloud(*rough_trailer_cloud), *refined_trailer_cloud, align);
        }
        if (Eigen::Vector3f slot_position;
            !mPlacementZones.empty() && locateAvailableArea(refined_trailer_cloud, LOAD_SIZE, slot_position))
        {
            const Eigen::Vector2f position_in_map = Eigen::Rotation2Df(trailer_pose.z()) * slot_position.head<2>();
            const Eigen::Vector3d available_position(position_in_map.x(), position_in_map.y(), trailer_bbox_min_z + 0.5f * LOAD_SIZE.z());
            const Eigen::Vector4d available_color(0.0, 1.0, 0.0, 0.6);
            available_marker = makeMarker(FRAME_ID, "available_area", 0, available_position, trailer_orientation,
                                          LOAD_SIZE.cast<double>(), available_color);

            perception_result.slot_position.x = position_in_map.x();
            perception_result.slot_position.y = position_in_map.y();
            perception_result.slot_position.z = slot_position.z();
            mResultPub->publish(perception_result);
        }
        visualization_msg.markers.push_back(available_marker);

        mResultPub->publish(perception_result);
        mVisualizationPub->publish(visualization_msg);

        publish_rate.sleep();
    }
}

bool FreeSpaceDetect::locateTrailer(const RawCloud::Ptr& cloud, feature3d::BBox& trailer_bbox)
{
    if (cloud->size() < 10)
    {
        RCLCPP_WARN(get_logger(), "Trailer detection needs at least 10 input points; got %zu", cloud->size());
        return false;
    }

    /* Find point cloud of trailer */
    static OrthographicProjector<pcl::PointXYZ> projector(View::TOP, 0.1f);
    projector.setCloud(cloud);
    const cv::Mat img = projector.projection();
    if (img.empty())
    {
        RCLCPP_ERROR(get_logger(), "Cloud projection is empty in locateTrailer!");
        return false;
    }

    cv::Mat clean_img, closed_img;
    filter2d::removeIsolatedPoints(img, clean_img);
    filter2d::close(clean_img, closed_img);

    const cv::Mat largest_component = feature2d::findLargestComponent(closed_img);
    if (largest_component.empty())
    {
        publishDebugImg(img);
        RCLCPP_WARN(get_logger(), "No connected component found in the trailer projection!");
        return false;
    }

    const auto rough_trailer_cloud = projector.extractCloud(largest_component);
    const auto middle_cloud = std::make_shared<RawCloud>();
    float min_z, max_z;
    try
    {
        const auto z_range = filter3d::getRange(rough_trailer_cloud);
        min_z = z_range.first;
        max_z = z_range.second;
        filter3d::getMiddleCloud(rough_trailer_cloud, *middle_cloud, 0.6);
    }
    catch (const std::invalid_argument& error)
    {
        RCLCPP_WARN(get_logger(), "Failed to get the trailer's height range: %s", error.what());
        return false;
    }

    const float height = max_z - min_z;
    if (!std::isfinite(height) || height <= 0.0f)
    {
        RCLCPP_WARN(get_logger(), "Invalid trailer height %.3f m from Z range [%.3f, %.3f] m", height, min_z, max_z);
        return false;
    }
    if (middle_cloud->size() < 20)
    {
        RCLCPP_WARN(get_logger(), "Trailer height filtering kept only %zu of %zu points (need 20)",
                    middle_cloud->size(), rough_trailer_cloud.size());
        return false;
    }



    RawCloud side_walls_cloud;
    cv::Mat debug_img;
    std::string failure_reason;
    if (!mParallelPlanesDetector.detect(middle_cloud, side_walls_cloud, trailer_bbox, &debug_img, &failure_reason))
    {
        RCLCPP_WARN(get_logger(), "Failed to detect the trailer's parallel side walls: %s", failure_reason.c_str());
        if (!debug_img.empty())
        {
            cv::imwrite("/home/avent/Desktop/TrailerLoadingPlacement/packages/perception/debug_img/debug_img.png", debug_img);
        }
        return false;
    }

    // cv::Mat debug_img;
    // cv::cvtColor(img, debug_img, cv::COLOR_GRAY2BGR);
    // debug_img.setTo(cv::Scalar(0, 255, 0), largest_component);
    publishDebugImg(debug_img);

    // Middle-height points locate the walls; use the untrimmed cloud for height.
    trailer_bbox.position.z() = min_z + 0.5f * height;
    trailer_bbox.dimensions.z() = height;
    return true;
}

bool FreeSpaceDetect::refineTrailerBBox(const RawCloud& cloud, feature3d::BBox& refined_trailer_bbox)
{
    const auto& outer = refined_trailer_bbox;
    if (!outer.position.allFinite() || !outer.dimensions.allFinite() || !std::isfinite(outer.yaw) ||
        (outer.dimensions.array() <= 0.0f).any())
    {
        RCLCPP_WARN(get_logger(), "Cannot refine an invalid outer trailer BBox");
        return false;
    }

    constexpr float min_inset = 0.03f;
    constexpr float search_depth = 0.35f;
    constexpr float edge_trim = search_depth;
    const Eigen::Vector3f lower(-outer.dimensions.x(), -0.5f * outer.dimensions.y(), -0.5f * outer.dimensions.z());
    const Eigen::Vector3f upper(0.0f, 0.5f * outer.dimensions.y(), 0.5f * outer.dimensions.z());
    const Eigen::Vector3f sample_lower = lower.array() + edge_trim;
    const Eigen::Vector3f sample_upper = upper.array() - edge_trim;
    if ((sample_lower.array() >= sample_upper.array()).any())
    {
        RCLCPP_WARN(get_logger(), "Trailer BBox is too small to separate its faces");
        return false;
    }

    const auto rotation = Eigen::AngleAxisf(-outer.yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    std::vector<Eigen::Vector3f> local_points;
    local_points.reserve(cloud.size());
    for (const auto& point : cloud)
    {
        if (pcl::isFinite(point))
        {
            local_points.push_back(rotation * (point.getVector3fMap() - outer.position));
        }
    }

    struct FaceSample
    {
        float inset;
        int u, v;
    };
    const auto innerFace = [&](const int axis, const bool lower_face) -> std::optional<float>
    {
        constexpr int grid_size = 4;
        constexpr std::ptrdiff_t min_samples = 30;
        constexpr float depth_step = 0.02f;
        constexpr float layer_width = 0.05f;
        const int u = (axis + 1) % 3;
        const int v = (axis + 2) % 3;
        const float boundary = lower_face ? lower[axis] : upper[axis];
        const float inward = lower_face ? 1.0f : -1.0f;
        const auto cell = [&](const Eigen::Vector3f& point, const int index)
        {
            const float fraction = (point[index] - sample_lower[index]) / (sample_upper[index] - sample_lower[index]);
            return std::min(static_cast<int>(fraction * grid_size), grid_size - 1);
        };

        std::vector<FaceSample> samples;
        for (const auto& point : local_points)
        {
            const float inset = inward * (point[axis] - boundary);
            if (inset >= min_inset && inset <= search_depth &&
                point[u] >= sample_lower[u] && point[u] <= sample_upper[u] &&
                point[v] >= sample_lower[v] && point[v] <= sample_upper[v])
            {
                samples.push_back({inset, cell(point, u), cell(point, v)});
            }
        }
        std::ranges::sort(samples, {}, &FaceSample::inset);

        // Prefer the innermost layer with broad coverage, not an isolated extreme.
        for (float end = search_depth; ; end = std::max(min_inset + layer_width, end - depth_step))
        {
            const auto first = std::ranges::lower_bound(samples, end - layer_width, {}, &FaceSample::inset);
            const auto last = std::ranges::upper_bound(first, samples.end(), end, {}, &FaceSample::inset);
            const auto count = last - first;
            if (count >= min_samples)
            {
                std::array<bool, grid_size> rows{}, columns{};
                std::array<bool, grid_size * grid_size> cells{};
                for (auto sample = first; sample != last; ++sample)
                {
                    rows[sample->u] = true;
                    columns[sample->v] = true;
                    cells[sample->u * grid_size + sample->v] = true;
                }
                if (std::ranges::count(rows, true) >= 3 && std::ranges::count(columns, true) >= 3 &&
                    std::ranges::count(cells, true) >= 8)
                {
                    const auto p95 = static_cast<std::ptrdiff_t>(0.95 * (count - 1));
                    return boundary + inward * (first + p95)->inset;
                }
            }
            if (end <= min_inset + layer_width)
            {
                return std::nullopt;
            }
        }
    };

    const auto rear = innerFace(0, true);
    const auto left = innerFace(1, true);
    const auto right = innerFace(1, false);
    const auto floor = innerFace(2, true);
    const auto roof = innerFace(2, false);
    if (!rear || !left || !right || !floor || !roof)
    {
        RCLCPP_WARN(get_logger(), "Insufficient inner-face coverage (rear=%d, -Y=%d, +Y=%d, floor=%d, roof=%d)",
                    rear.has_value(), left.has_value(), right.has_value(), floor.has_value(), roof.has_value());
        return false;
    }

    const Eigen::Vector3f dimensions(-*rear, 2.0f * std::min(-*left, *right), *roof - *floor);
    if ((dimensions.array() <= 0.0f).any())
    {
        RCLCPP_WARN(get_logger(), "Inner faces do not enclose a positive-volume trailer BBox");
        return false;
    }
    refined_trailer_bbox.dimensions = dimensions;
    refined_trailer_bbox.position.z() += 0.5f * (*floor + *roof);
    return true;
}

bool FreeSpaceDetect::estimateRampPose(const RawCloud::Ptr& cloud, Eigen::Vector3f& ramp_position, float& ramp_tilt, Eigen::Vector2f& ramp_size) const
{
    if (cloud->size() < 100)
    {
        RCLCPP_WARN(get_logger(), "There are too few points for ramp detection!");
        return false;
    }
    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PARALLEL_PLANE); // ramp 与 y 轴平行
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(100);
    seg.setDistanceThreshold(0.03);
    seg.setAxis(Eigen::Vector3f(0.0f, 1.0f, 0.0f)); // Y 轴
    seg.setEpsAngle(2.0 * M_PI / 180.0); // 允许偏差 2°
    seg.setInputCloud(cloud);

    pcl::PointIndices inliers;
    pcl::ModelCoefficients coefficients;
    seg.segment(inliers, coefficients);

    if (inliers.indices.size() < 30 || coefficients.values.size() < 4)
    {
        RCLCPP_WARN(get_logger(), "Failed to fit the ramp plane!");
        return false;
    }

    Eigen::Vector3f normal(coefficients.values[0], coefficients.values[1], coefficients.values[2]);
    const float normal_length = normal.norm();
    if (normal_length < 1.0e-6f)
    {
        RCLCPP_WARN(get_logger(), "Ramp plane has an invalid normal!");
        return false;
    }
    normal /= normal_length;
    const float plane_offset = coefficients.values[3] / normal_length;

    Eigen::Vector3f ramp_direction = Eigen::Vector3f::UnitY().cross(normal);
    const float direction_length = ramp_direction.norm();
    if (direction_length < 1.0e-6f)
    {
        RCLCPP_WARN(get_logger(), "Ramp direction is degenerate!");
        return false;
    }
    ramp_direction /= direction_length;
    if (ramp_direction.x() < 0.0f)
    {
        ramp_direction = -ramp_direction;
    }

    float min_ramp = std::numeric_limits<float>::max();
    float max_ramp = std::numeric_limits<float>::lowest();
    float min_width = std::numeric_limits<float>::max();
    float max_width = std::numeric_limits<float>::lowest();
    for (const int index : inliers.indices)
    {
        const auto& point = cloud->points[static_cast<std::size_t>(index)];
        const Eigen::Vector3f position(point.x, point.y, point.z);
        const float ramp_coordinate = ramp_direction.dot(position);
        min_ramp = std::min(min_ramp, ramp_coordinate);
        max_ramp = std::max(max_ramp, ramp_coordinate);
        min_width = std::min(min_width, point.y);
        max_width = std::max(max_width, point.y);
    }

    const float ramp_length = max_ramp - min_ramp;
    const float ramp_width = max_width - min_width;
    if (ramp_length <= 0.0f || ramp_width <= 0.0f)
    {
        RCLCPP_WARN(get_logger(), "Ramp plane has invalid dimensions!");
        return false;
    }

    const float ramp_coordinate = 0.5f * (min_ramp + max_ramp);
    const float width_coordinate = 0.5f * (min_width + max_width);
    ramp_position = ramp_direction * ramp_coordinate + Eigen::Vector3f::UnitY() * width_coordinate - normal * plane_offset;
    ramp_tilt = std::atan2(-normal.x(), normal.z());
    ramp_size = Eigen::Vector2f(ramp_length, ramp_width);
    return true;
}

bool FreeSpaceDetect::planPlacementZone(const Eigen::Vector3f& trailer_pose, const Eigen::Vector2f& trailer_size, const Eigen::Vector2f& load_size)
{
    mPlacementZones.clear();
    if (!trailer_pose.allFinite() || !trailer_size.allFinite() || !load_size.allFinite() || (trailer_size.array() <= 0.0f).any() || (
            load_size.array() <= 0.0f).any())
    {
        RCLCPP_WARN(get_logger(), "Invalid trailer pose or dimensions for placement planning!");
        return false;
    }

    if ((load_size.array() > trailer_size.array()).any())
    {
        RCLCPP_WARN(get_logger(), "Load footprint does not fit within the trailer!");
        return false;
    }

    constexpr float count_tolerance = 1.0e-6f;
    const int longitudinal_count = std::floor(trailer_size.x() / load_size.x() + count_tolerance);
    const int lateral_count = std::floor(trailer_size.y() / load_size.y() + count_tolerance);
    if (longitudinal_count > std::numeric_limits<int>::max() || lateral_count > std::numeric_limits<int>::max())
    {
        RCLCPP_WARN(get_logger(), "Requested placement grid is too large!");
        return false;
    }

    const int rows = longitudinal_count;
    const int columns = lateral_count;
    const std::size_t zone_count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns);
    if (zone_count > mPlacementZones.max_size())
    {
        RCLCPP_WARN(get_logger(), "Requested placement grid is too large!");
        return false;
    }
    mPlacementZones.reserve(zone_count);

    const float first_x = trailer_pose.x() - trailer_size.x() + 0.5f * load_size.x();
    const float first_y = trailer_pose.y() - 0.5f * static_cast<float>(columns) * load_size.y() + 0.5f * load_size.y();
    for (int row = 0; row < rows; ++row)
    {
        const float center_x = first_x + static_cast<float>(row) * load_size.x();
        for (int column = 0; column < columns; ++column)
        {
            const float center_y = first_y + static_cast<float>(column) * load_size.y();
            mPlacementZones.emplace_back(center_x, center_y);
        }
    }

    RCLCPP_INFO(get_logger(), "Planned %zu placement zones (%d rows, %d columns)!", mPlacementZones.size(), rows, columns);

    return true;
}

static bool isSweepCollisionFree(const RawCloud& cloud, const Eigen::Vector3f& from, const Eigen::Vector3f& to,
                                 const Eigen::Vector3f& load_size, const float clearance)
{
    const float half_x = 0.5f * load_size.x() + clearance;
    const float half_y = 0.5f * load_size.y() + clearance;

    const float min_x = std::min(from.x(), to.x()) - half_x;
    const float max_x = std::max(from.x(), to.x()) + half_x;
    const float min_y = std::min(from.y(), to.y()) - half_y;
    const float max_y = std::max(from.y(), to.y()) + half_y;

    const float min_z = std::min(from.z(), to.z()) - clearance;
    const float max_z = std::max(from.z(), to.z()) + load_size.z() + clearance;

    return !std::ranges::any_of(cloud, [&](const auto& point)
    {
        return pcl::isFinite(point) && point.x >= min_x && point.x <= max_x &&
               point.y >= min_y && point.y <= max_y &&
               point.z >= min_z && point.z <= max_z;
    });
}

static bool pushToTopLeft(const RawCloud& obstacle_cloud, const Eigen::Vector3f& load_size, Eigen::Vector3f& position,
                          const float min_center_x, const float min_center_y)
{
    constexpr float clearance = 0.0f;
    constexpr float initial_step = 0.02f;
    constexpr std::size_t max_iterations = 20000;

    if (!isSweepCollisionFree(obstacle_cloud, position, position, load_size, clearance))
    {
        return false;
    }

    float step = initial_step;
    bool x_first = true;

    const auto try_move = [&](const int axis, const float delta) -> bool
    {
        Eigen::Vector3f candidate = position;
        candidate[axis] += delta;

        // Keep the box inside the search boundary.
        if (axis == 0 && candidate.x() < min_center_x)
        {
            return false;
        }

        if (axis == 1 && candidate.y() < min_center_y)
        {
            return false;
        }

        if (!isSweepCollisionFree(obstacle_cloud, position, candidate,
                                  load_size, clearance))
        {
            return false;
        }

        position = candidate;
        return true;
    };

    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration)
    {
        constexpr float min_step = 0.001f;
        bool moved_x = false;
        bool moved_y = false;

        // Alternate the movement priority.
        if (x_first)
        {
            moved_x = try_move(0, -step);
            moved_y = try_move(1, -step);
        }
        else
        {
            moved_y = try_move(1, -step);
            moved_x = try_move(0, -step);
        }

        x_first = !x_first;

        // At least one direction can still move.
        if (moved_x || moved_y)
        {
            continue;
        }

        // Both directions are blocked.
        if (step <= min_step)
        {


            return true;
        }

        // Reduce the step size and retry both directions.
        step = std::max(step * 0.5f, min_step);
    }

    return false;
}

bool FreeSpaceDetect::locateAvailableArea(const RawCloud::Ptr& trailer_cloud, const Eigen::Vector3f& load_size, Eigen::Vector3f& slot_position) const
{
    if (!trailer_cloud || trailer_cloud->size() < 100 || !load_size.allFinite() || (load_size.array() <= 0.0f).any())
    {
        RCLCPP_WARN(get_logger(), "Invalid point cloud or load dimensions for available-area detection!");
        return false;
    }

    const auto floor_cloud = std::make_shared<RawCloud>();
    const auto cloud_without_floor = std::make_shared<RawCloud>();
    const float floor_z = feature3d::detectFloor(*trailer_cloud, floor_cloud, cloud_without_floor);
    if (floor_cloud->size() < 100)
    {
        RCLCPP_WARN(get_logger(), "Failed to detect the trailer floor!");
        return false;
    }

    constexpr float resolution = 0.1f;
    OrthographicProjector<pcl::PointXYZ> projector(View::TOP, resolution);
    projector.setCloud(floor_cloud);
    const cv::Mat projection = projector.projection();
    cv::Mat floor_img;
    filter2d::close(projection, floor_img, 1);

    cv::Mat debug_img;
    cv::cvtColor(floor_img, debug_img, cv::COLOR_GRAY2BGR);

    int footprint_width = static_cast<int>(std::ceil(load_size.x() / resolution));
    int footprint_height = static_cast<int>(std::ceil(load_size.y() / resolution));
    footprint_width += (footprint_width % 2 == 0);
    footprint_height += (footprint_height % 2 == 0);
    if (footprint_width > floor_img.cols || footprint_height > floor_img.rows)
    {
        RCLCPP_WARN(get_logger(), "Load footprint is too large for the floor projection!");
        return false;
    }

    const cv::Mat footprint = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(footprint_width, footprint_height));
    cv::Mat available_img;
    cv::erode(floor_img, available_img, footprint, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));

    std::vector<cv::Point> feasible_points;
    cv::findNonZero(available_img, feasible_points);
    if (feasible_points.empty())
    {
        // publishDebugImg(debug_img);
        RCLCPP_WARN(get_logger(), "Can't find any available area on the image!");
        return false;
    }

    std::ranges::sort(feasible_points, std::less{}, &cv::Point::x);
    const auto slot_position_img = std::ranges::max_element(feasible_points.begin(),
                                                            feasible_points.begin() +
                                                            std::min<long>(60, static_cast<long>(feasible_points.size())),
                                                            {}, &cv::Point::y);
    const auto slot_coordinate_nominal = projector.getCoordinate(*slot_position_img);
    const auto nearest_zone = std::ranges::min_element(mPlacementZones, {}, [slot_coordinate_nominal](const Eigen::Vector2f& zone)
                                                           {
                                                               return (zone - slot_coordinate_nominal).squaredNorm();
                                                           });
    slot_position = Eigen::Vector3f(nearest_zone->x(), nearest_zone->y(), floor_z + 0.01f);

    const cv::Rect slot_rect(slot_position_img->x - footprint_width / 2, slot_position_img->y - footprint_height / 2,
                             footprint_width, footprint_height);
    cv::rectangle(debug_img, slot_rect, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    cv::circle(debug_img, *slot_position_img, 2, cv::Scalar(0, 0, 255), cv::FILLED, cv::LINE_AA);
    // publishDebugImg(debug_img);

    if (constexpr uint32_t points_tolerance = 20;
        filter3d::checkSpace(*cloud_without_floor, slot_position, load_size) < points_tolerance)
    {
        return true;
    }

    const auto slot_cloud = std::make_shared<RawCloud>();
    constexpr float dilate_size = 0.1f;
    feature3d::ROI slot_roi = {.min_x = -0.5f * load_size.x() - dilate_size, .max_x = 0.5f * load_size.x() + dilate_size,
                    .min_y = -0.5f * load_size.y() - dilate_size, .max_y = 0.5f * load_size.y() + dilate_size, .min_z = 0.0,
                    .max_z = load_size.z()};
    filter3d::getCloud(*cloud_without_floor, slot_cloud, nullptr, slot_roi, slot_position);

    if (Eigen::Vector3f refined_slot_position = slot_position + Eigen::Vector3f(0.5f * load_size.x(), 0.5f * load_size.y(), 0.0f);
        !pushToTopLeft(*slot_cloud, load_size, refined_slot_position, slot_position.x(), slot_position.y()))
    {
        return false;
    }
    else
    {
        slot_position = refined_slot_position;
    }

    return true;
}