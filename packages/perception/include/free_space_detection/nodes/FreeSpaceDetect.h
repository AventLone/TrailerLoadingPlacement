#pragma once
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <cv_bridge/cv_bridge.hpp>
#include "free_space_detection/msg/perception_result.hpp"
#include <opencv2/imgproc.hpp>
#include "free_space_detection/types/common.hpp"
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include "free_space_detection/types/history_buffer.hpp"
#include "free_space_detection/types/QoS.hpp"
#include "free_space_detection/estimator/parallel_plane.h"

class FreeSpaceDetect final : public rclcpp::Node
{
    const std::string global_frame_id = "map";

    // static geometry_msgs::msg::Quaternion toQuaternionMsg(const double yaw)
    // {
    //     tf2::Quaternion tf2_quat;
    //     tf2_quat.setRPY(0.0, 0.0, yaw);
    //     geometry_msgs::msg::Quaternion geom_quat;
    //     tf2::convert(tf2_quat, geom_quat);
    //     return geom_quat;
    // }

public:
    explicit FreeSpaceDetect(const std::string& name, const rclcpp::NodeOptions& options) : rclcpp::Node(name, options),
        mTfBuffer(this->get_clock()), mTfListener(mTfBuffer),
        mParallelPlanesDetector(estimator::ParallelPlanePair::Config{.distance_range = {1.5f, 6.0f}})
    {
        declareParameters();
        initSubscriptions();
        initPublishers();
        mWorker = std::thread(&FreeSpaceDetect::workingLoop, this);
        RCLCPP_INFO(get_logger(), "The node has been activated.");
    }

    ~FreeSpaceDetect() override
    {
        {
            std::unique_lock lock(mBufferMutex);
            mIsShutdown = true;
        }
        mTriggerEvent.notify_one();
        if (mWorker.joinable())
        {
            mWorker.join();
        }
        RCLCPP_INFO(get_logger(), "The node has been shutdown.");
    }

private:
    /* Received Data Buffer */
    bool mHasGoal{false}, mIsShutdown{false};
    std::mutex mBufferMutex;
    std::condition_variable mTriggerEvent;
    std::queue<sensor_msgs::msg::PointCloud2::ConstSharedPtr> mCloudBuffer;
    std::thread mWorker;

    geometry_msgs::msg::PoseStamped mGoalMsg;

    /** Subscribers **/
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr mDynamicCloudMapSub;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr mGoalSub;

    /** Publishers **/
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mDebugImgPub;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr mVisualizationPub;
    rclcpp::Publisher<free_space_detection::msg::PerceptionResult>::SharedPtr mResultPub;

    /* TF */
    tf2_ros::Buffer mTfBuffer;
    tf2_ros::TransformListener mTfListener;

    /* Algorithm Logic: History Data */
    bool mExploreTrailer{true}, mTrailerFound{false};
    Eigen::Vector3f mTrailerPose;
    std::vector<Eigen::Vector2f> mPlacementZones;

    estimator::ParallelPlanePair mParallelPlanesDetector;

    void declareParameters()
    {
        declare_parameters<std::string>("Topics", {
                    {"DynamicCloudMap", "/dynamic_cloud_map"},
                    {"Visualization", "visualization"},
                    {"DebugImage", "debug_image"},
                    {"DetectedResult", "detected_result"}
                });
    }

    void initSubscriptions()
    {
        mGoalSub = create_subscription<geometry_msgs::msg::PoseStamped>("/goal_pose", rclcpp::ServicesQoS(),
                    [this](const geometry_msgs::msg::PoseStamped::ConstSharedPtr& goal_msg) -> void
                        {
                            RCLCPP_INFO(get_logger(), "Received a goal...");
                            this->mGoalMsg = *goal_msg;
                            {
                                std::lock_guard lock(mBufferMutex);
                                this->mHasGoal = true;
                            }
                            reset();
                            this->mTriggerEvent.notify_one();
                        });

        mDynamicCloudMapSub = create_subscription<sensor_msgs::msg::PointCloud2>(get_parameter("Topics.DynamicCloudMap").as_string(),
                                                                       free_space_detection::qos::RELIABLE_LATEST,
                                                                       [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
                                                                             {
                                                                                 std::lock_guard lock(mBufferMutex);
                                                                                 while (!mCloudBuffer.empty())
                                                                                 {
                                                                                    mCloudBuffer.pop();
                                                                                 }
                                                                                 mCloudBuffer.push(std::move(msg));
                                                                                 this->mTriggerEvent.notify_one();
                                                                             });
    }

    void initPublishers()
    {
        mVisualizationPub = create_publisher<visualization_msgs::msg::MarkerArray>(get_parameter("Topics.Visualization").as_string(),
                                                                                   free_space_detection::qos::SENSOR_LATEST);
        mDebugImgPub = create_publisher<sensor_msgs::msg::Image>(get_parameter("Topics.DebugImage").as_string(),
                                                                 free_space_detection::qos::SENSOR_LATEST);
        mResultPub = create_publisher<free_space_detection::msg::PerceptionResult>(get_parameter("Topics.DetectedResult").as_string(),
                                                                                   free_space_detection::qos::RELIABLE_LATEST);
    }

    void publishDebugImg(const cv::Mat& img) const
    {
        if (img.empty())
        {
            RCLCPP_WARN(get_logger(), "Cannot publish an empty debug image!");
            return;
        }

        cv::Mat rgb_img;
        switch (img.type())
        {
            case CV_8UC1:
                cv::cvtColor(img, rgb_img, cv::COLOR_GRAY2RGB);
                break;
            case CV_8UC3:
                cv::cvtColor(img, rgb_img, cv::COLOR_BGR2RGB);
                break;
            case CV_8UC4:
                cv::cvtColor(img, rgb_img, cv::COLOR_BGRA2RGB);
                break;
            default:
                RCLCPP_WARN(get_logger(), "Unsupported debug image type: %d", img.type());
                return;
        }

        cv_bridge::CvImage img_bridge;
        img_bridge.header.stamp = this->now(); // Optional: set a timestamp
        img_bridge.header.frame_id = "camera_frame";
        img_bridge.encoding = sensor_msgs::image_encodings::RGB8; // e.g., "bgr8"
        img_bridge.image = std::move(rgb_img);
        sensor_msgs::msg::Image img_msg;
        img_bridge.toImageMsg(img_msg);
        mDebugImgPub->publish(img_msg);
    }

    /* Sub detection modules */
    void reset()
    {
        mPlacementZones.clear();
    }

    bool locateTrailer(const RawCloud::Ptr& cloud, feature3d::BBox& trailer_bbox);

    // Shrinks an outer BBox to five observed inner faces, keeping front X/Y and yaw fixed.
    // If any face lacks support, returns false without modifying the BBox.
    bool refineTrailerBBox(const RawCloud& cloud, feature3d::BBox& refined_trailer_bbox);

    bool estimateRampPose(const RawCloud::Ptr& cloud, Eigen::Vector3f& ramp_position, float& ramp_tilt, Eigen::Vector2f& ramp_size) const;

    bool planPlacementZone(const Eigen::Vector3f& trailer_pose, const Eigen::Vector2f& trailer_size, const Eigen::Vector2f& load_size);

    bool locateAvailableArea(const RawCloud::Ptr& trailer_cloud, const Eigen::Vector3f& load_size, Eigen::Vector3f& slot_position) const;

    void workingLoop();

    visualization_msgs::msg::Marker makeMarker(const std::string_view frame_id, const std::string_view ns, const int id,
        const Eigen::Vector3d& position, const tf2::Quaternion& orientation, const Eigen::Vector3d& scale, const Eigen::Vector4d& color,
        const int type = visualization_msgs::msg::Marker::CUBE,
        const int action = visualization_msgs::msg::Marker::ADD) const
    {
        visualization_msgs::msg::Marker msg;
        msg.header.frame_id = frame_id;
        msg.header.stamp = this->now();
        msg.ns = ns;
        msg.id = id;
        msg.type = type;
        msg.action = action;

        msg.pose.position.x = position.x();
        msg.pose.position.y = position.y();
        msg.pose.position.z = position.z();
        msg.pose.orientation = tf2::toMsg(orientation);

        msg.scale.x = scale.x();
        msg.scale.y = scale.y();
        msg.scale.z = scale.z();

        msg.color.r = static_cast<float>(color.x());
        msg.color.g = static_cast<float>(color.y());
        msg.color.b = static_cast<float>(color.z());
        msg.color.a = static_cast<float>(color.w());
        return msg;
    }
};