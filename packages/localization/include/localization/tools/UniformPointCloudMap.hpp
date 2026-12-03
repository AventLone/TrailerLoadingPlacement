#pragma once
#include "localization/types/common.hpp"
#include <boost/container/small_vector.hpp>


class UniformPointCloudMap
{
public:
    [[nodiscard]] std::size_t insert(const RawCloud& scan)
    {
        std::size_t invalid_count = 0;
        for (const auto& point : scan)
        {
            const Eigen::Vector3f position = point.getVector3fMap();
            const Eigen::Array3i cell = (position.array() / MIN_SPACING).floor().cast<int>();
            constexpr int min_index = std::numeric_limits<int>::min() + 1;
            constexpr int max_index = std::numeric_limits<int>::max() - 1;
            if (!((cell >= min_index).all() && (cell <= max_index).all()))
            {
                ++invalid_count;
                continue;
            }

            const VoxelKey key{cell.x(), cell.y(), cell.z()};
            if (!hasCloseNeighbor(key, position))
            {
                mCells[key].push_back(mCloud.size());
                mCloud.push_back(point);
            }
        }
        return invalid_count;
    }

    const RawCloud& cloud() const noexcept
    {
        return mCloud;
    }

private:
    static constexpr float MIN_SPACING = 0.1f;
    static constexpr float MIN_SPACING_SQUARE = MIN_SPACING * MIN_SPACING;

    bool hasCloseNeighbor(const VoxelKey& key, const Eigen::Vector3f& position) const
    {
        // A point closer than one cell width must be in this cell or one of its 26 neighbors.
        constexpr std::array offsets{0, -1, 1};
        for (const int dx : offsets)
        {
            for (const int dy : offsets)
            {
                for (const int dz : offsets)
                {
                    if (const auto it = mCells.find(VoxelKey{key.i + dx, key.j + dy, key.k + dz});
                        it != mCells.end())
                    {
                        for (const auto index : it->second)
                        {
                            if ((mCloud[index].getVector3fMap() - position).squaredNorm() < MIN_SPACING_SQUARE)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    RawCloud mCloud;
    boost::unordered_flat_map<VoxelKey, boost::container::small_vector<std::size_t, 1>> mCells;
};
