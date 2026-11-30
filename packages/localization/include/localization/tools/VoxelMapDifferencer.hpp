#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <boost/unordered/unordered_flat_set.hpp>

#include "localization/types/common.hpp"

namespace sensa
{
template<typename PointT>
class VoxelMapDifferencer
{
    static constexpr float RESOLUTION = 0.05f;
    static constexpr float INVERSE_VOXEL_SIZE = 1.0f / RESOLUTION;
    static constexpr size_t INVALID_POINT_INDEX = std::numeric_limits<size_t>::max();

    using Cloud = pcl::PointCloud<PointT>;
    using StaticMap = boost::unordered_flat_set<VoxelKey>;

    struct ForegroundVoxel
    {
        uint32_t observed_frames{0};
        uint64_t last_observed_frame{0};
        PointT representative{}; // 离体素中心最近的原始点，保留全部点字段
        float center_distance_sq{std::numeric_limits<float>::infinity()};
        size_t output_index{INVALID_POINT_INDEX}; // 未达到稳定阈值时尚无输出点
    };

    using ForegroundMap = boost::unordered_flat_map<VoxelKey, ForegroundVoxel>;

public:
    explicit VoxelMapDifferencer(const float background_tolerance = 0.05f, const uint32_t min_observed_frames = 3)
        : mToleranceSq(background_tolerance * background_tolerance), mMinObservedFrames(min_observed_frames)
    {
        if (background_tolerance < 0 || min_observed_frames == 0)
        {
            throw std::invalid_argument("Invalid voxel map parameters");
        }

        mSearchRange = std::max(1, static_cast<int>(std::ceil(background_tolerance / RESOLUTION)));
    }

    // =====================================
    // 1. 构建静态 Warehouse Map
    // =====================================
    void buildStaticMap(const Cloud& cloud)
    {
        mStaticMap.clear();
        mStaticMap.reserve(cloud.size());

        for (const auto& point : cloud.points)
        {
            if (!isFinite(point))
            {
                continue;
            }

            VoxelKey key = pointToVoxel(point);
            mStaticMap.insert(key);
        }

        resetForeground();
    }

    // =====================================
    // 2. 输入一帧实时点云
    // =====================================
    void addFrame(const Cloud& cloud)
    {
        // 允许直接输入本对象返回的点云，避免追加时使输入迭代器失效。
        if (&cloud == &mForegroundCloud)
        {
            const Cloud snapshot = cloud;
            addFrame(snapshot);
            return;
        }

        ++mFrameCount;

        // 逐点进行静态背景差分
        for (const auto& point : cloud.points)
        {
            if (!isFinite(point))
            {
                continue;
            }

            if (isStaticBackground(point))
            {
                continue;
            }

            const VoxelKey key = pointToVoxel(point);
            auto [it, inserted] = mForegroundMap.try_emplace(key);
            auto& voxel = it->second;

            const float dx = point.x - (key.i + 0.5f) * RESOLUTION;
            const float dy = point.y - (key.j + 0.5f) * RESOLUTION;
            const float dz = point.z - (key.k + 0.5f) * RESOLUTION;
            const float center_distance_sq = dx * dx + dy * dy + dz * dz;
            const bool update_representative = inserted || center_distance_sq < voxel.center_distance_sq;
            if (update_representative)
            {
                voxel.representative = point;
                voxel.center_distance_sq = center_distance_sq;
            }

            if (voxel.last_observed_frame != mFrameCount)
            {
                voxel.last_observed_frame = mFrameCount;
                // 同一帧只计数一次，达到阈值后停止累加，避免计数溢出。
                if (voxel.observed_frames < mMinObservedFrames)
                {
                    ++voxel.observed_frames;
                }
            }

            if (voxel.observed_frames < mMinObservedFrames)
            {
                continue;
            }

            if (voxel.output_index == INVALID_POINT_INDEX)
            {
                const size_t output_index = mForegroundCloud.size();
                mForegroundCloud.push_back(voxel.representative);
                voxel.output_index = output_index;
            }
            else if (update_representative)
            {
                mForegroundCloud[voxel.output_index] = voxel.representative;
            }
        }
    }

    // =====================================
    // 3. 提取稳定的前景点云
    // =====================================
    // 每个稳定体素仅保留一个代表点，内容随 addFrame/resetForeground 更新。
    const Cloud& getForegroundCloud() const noexcept
    {
        return mForegroundCloud;
    }

    // =====================================
    // 4. 清空累计前景，保留静态背景地图
    // =====================================
    void resetForeground()
    {
        mForegroundMap.clear();
        mForegroundCloud.clear();
        mForegroundCloud.height = 1;
        mFrameCount = 0;
    }

    size_t getStaticVoxelCount() const
    {
        return mStaticMap.size();
    }

    size_t getForegroundVoxelCount() const
    {
        return mForegroundMap.size();
    }

    uint64_t getFrameCount() const
    {
        return mFrameCount;
    }

private:

    const float mToleranceSq;
    int mSearchRange;

    const uint32_t mMinObservedFrames;
    uint64_t mFrameCount{0};

    StaticMap mStaticMap;
    ForegroundMap mForegroundMap;

    Cloud mForegroundCloud;

    static VoxelKey pointToVoxel(const PointT& point)
    {
        return VoxelKey{static_cast<int>(std::floor(point.x * INVERSE_VOXEL_SIZE)),
                        static_cast<int>(std::floor(point.y * INVERSE_VOXEL_SIZE)),
                        static_cast<int>(std::floor(point.z * INVERSE_VOXEL_SIZE))};
    }

    static bool isFinite(const PointT& p)
    {
        return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

    // 计算点到 voxel AABB 的最短距离平方
    static float distanceToVoxelSq(const PointT& point, const VoxelKey& key)
    {
        const float min_x = key.i * RESOLUTION;
        const float min_y = key.j * RESOLUTION;
        const float min_z = key.k * RESOLUTION;

        const float max_x = min_x + RESOLUTION;
        const float max_y = min_y + RESOLUTION;
        const float max_z = min_z + RESOLUTION;

        const float dx = std::max({min_x - point.x, 0.0f, point.x - max_x});
        const float dy = std::max({min_y - point.y, 0.0f, point.y - max_y});
        const float dz = std::max({min_z - point.z, 0.0f, point.z - max_z});

        return dx * dx + dy * dy + dz * dz;
    }

    // 判断实时点是否属于静态背景
    bool isStaticBackground(const PointT& p) const
    {
        if (mStaticMap.empty())
        {
            return false;
        }

        const VoxelKey center = pointToVoxel(p);

        for (int dx = -mSearchRange; dx <= mSearchRange; ++dx)
        {

            for (int dy = -mSearchRange; dy <= mSearchRange; ++dy)
            {

                for (int dz = -mSearchRange; dz <= mSearchRange; ++dz)
                {

                    VoxelKey key {center.i + dx, center.j + dy, center.k + dz};

                    if (mStaticMap.find(key) == mStaticMap.end())
                    {
                        continue;
                    }

                    if (distanceToVoxelSq(p, key) <= mToleranceSq)
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

};

} // namespace sensa
