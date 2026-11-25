#pragma once
#include <Eigen/Geometry>
#include <visualization_msgs/msg/marker.hpp>
#include "free_space_detection/types/point_cloud.hpp"

using RawCloud = pcl::PointCloud<pcl::PointXYZ>;
using ColoredCloud = pcl::PointCloud<pcl::PointXYZRGB>;

using SemanticCloud = pcl::PointCloud<SemanticPoint>;
using SemanticCloudPtr = std::unique_ptr<SemanticCloud>;

namespace feature3d
{
struct ROI
{
    float min_x, max_x;
    float min_y, max_y;
    float min_z, max_z;

    template<class PointT>
    bool enclose(const PointT& point) const noexcept
    {
        return point.x > min_x && point.x < max_x &&
               point.y > min_y && point.y < max_y &&
               point.z > min_z && point.z < max_z;
    }

    template<class PointT>
    static ROI getBBox(const pcl::PointCloud<PointT>& cloud)
    {
        ROI roi{};
        if (cloud.empty())
        {
            return roi;
        }

        roi.min_x = roi.max_x = cloud.points[0].x;
        roi.min_y = roi.max_y = cloud.points[0].y;
        roi.min_z = roi.max_z = cloud.points[0].z;

        for (const auto& point : cloud.points)
        {
            roi.min_x = std::min(roi.min_x, point.x);
            roi.max_x = std::max(roi.max_x, point.x);
            roi.min_y = std::min(roi.min_y, point.y);
            roi.max_y = std::max(roi.max_y, point.y);
            roi.min_z = std::min(roi.min_z, point.z);
            roi.max_z = std::max(roi.max_z, point.z);
        }

        return roi;
    }
};

struct BBox
{
    Eigen::Vector3f position, dimensions;

    float yaw;

    visualization_msgs::msg::Marker toMarker() const
    {
        const Eigen::Quaterniond orientation(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
        // A CUBE marker is centered on the box, not on its front face.
        const Eigen::Vector3d center = position.cast<double>() + orientation * Eigen::Vector3d(-0.5 * dimensions.x(), 0.0, 0.0);

        visualization_msgs::msg::Marker marker;
        marker.type = visualization_msgs::msg::Marker::CUBE;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.position.x = center.x();
        marker.pose.position.y = center.y();
        marker.pose.position.z = center.z();
        marker.pose.orientation.x = orientation.x();
        marker.pose.orientation.y = orientation.y();
        marker.pose.orientation.z = orientation.z();
        marker.pose.orientation.w = orientation.w();
        marker.scale.x = dimensions.x();
        marker.scale.y = dimensions.y();
        marker.scale.z = dimensions.z();
        marker.color.a = 1.0;
        marker.color.r = 1.0;
        marker.color.g = 1.0;
        marker.color.b = 1.0;
        return marker;
    }

    template<class PointT>
    bool enclose(const PointT& point) const noexcept
    {
        return prepareContainment().enclose(point);
    }

    // Return enclosed points in the input frame, preserving their order and fields.
    template<class PointT>
    pcl::PointCloud<PointT> extractCloud(const pcl::PointCloud<PointT>& cloud) const
    {
        pcl::PointCloud<PointT> enclosed_cloud;
        enclosed_cloud.reserve(cloud.size());

        const auto containment = prepareContainment();
        for (const auto& point : cloud)
        {
            if (containment.enclose(point))
            {
                enclosed_cloud.push_back(point);
            }
        }

        return enclosed_cloud;
    }

private:
    struct Containment
    {
        Eigen::Matrix3f inverse_rotation;
        Eigen::Vector3f origin;
        Eigen::Vector3f min_corner, max_corner;

        template<class PointT>
        bool enclose(const PointT& point) const noexcept
        {
            const Eigen::Vector3f local_point = inverse_rotation * (Eigen::Vector3f(point.x, point.y, point.z) - origin);
            return (local_point.array() >= min_corner.array()).all() && (local_point.array() <= max_corner.array()).all();
        }
    };

    Containment prepareContainment() const noexcept
    {
        // The origin is the front-face center; the box extends along local -X.
        return {
            Eigen::AngleAxisf(-yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix(),
            position,
            Eigen::Vector3f(-dimensions.x(), -0.5f * dimensions.y(), -0.5f * dimensions.z()),
            Eigen::Vector3f(0.0f, 0.5f * dimensions.y(), 0.5f * dimensions.z())
        };
    }
};

enum : int
{
    AxisX = 0,
    AxisY = 1,
    AxisZ = 2
};

}
