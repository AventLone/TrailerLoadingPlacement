#include "localization/tools/VoxelMapDifferencer.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <utility>

namespace
{
using Point = pcl::PointXYZI;
using Differencer = sensa::VoxelMapDifferencer<Point>;
using Cloud = Differencer::Cloud;
using Key = std::array<int, 3>;

static_assert(std::is_same_v<decltype(std::declval<const Differencer&>().getForegroundCloud()), const Cloud&>);

void require(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

Point point(float x, float y, float z, float id)
{
    Point result;
    result.x = x;
    result.y = y;
    result.z = z;
    result.intensity = id;
    return result;
}

Key key(const Point& p)
{
    return {static_cast<int>(std::floor(p.x * 10.0f)),
            static_cast<int>(std::floor(p.y * 10.0f)),
            static_cast<int>(std::floor(p.z * 10.0f))};
}

// Independent reference: retain every point and the set of frames observing each voxel.
struct Reference
{
    std::map<Key, std::set<uint64_t>> observations;
    std::map<Key, size_t> output_indices;
    Cloud all_points;
    uint64_t frame_count{0};

    void addFrame(const Cloud& frame)
    {
        ++frame_count;
        for (const auto& p : frame)
        {
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
            {
                observations[key(p)].insert(frame_count);
                all_points.push_back(p);
            }
        }
    }

    void check(const Differencer& differencer, uint32_t threshold)
    {
        auto centerDistance = [](const Point& p, const Key& cell)
        {
            const Eigen::Vector3f center((cell[0] + 0.5f) * 0.1f,
                                         (cell[1] + 0.5f) * 0.1f,
                                         (cell[2] + 0.5f) * 0.1f);
            return (p.getVector3fMap() - center).squaredNorm();
        };
        std::map<Key, Point> expected;
        for (const auto& p : all_points)
        {
            const Key cell = key(p);
            if (observations.at(cell).size() >= threshold)
            {
                auto [it, inserted] = expected.try_emplace(cell, p);
                if (!inserted && centerDistance(p, cell) < centerDistance(it->second, cell))
                {
                    it->second = p;
                }
            }
        }
        const auto& foreground = differencer.getForegroundCloud();
        require(foreground.size() == expected.size(), "Expected exactly one point per stable voxel");
        std::set<Key> actual;
        for (size_t index = 0; index < foreground.size(); ++index)
        {
            const auto& p = foreground[index];
            const Key cell = key(p);
            require(expected.contains(cell) && actual.insert(cell).second,
                    "Unexpected or duplicate output voxel");
            const auto& representative = expected.at(cell);
            require(p.x == representative.x && p.y == representative.y && p.z == representative.z &&
                    p.intensity == representative.intensity, "Representative point or attributes differ from reference");
            const auto [it, inserted] = output_indices.try_emplace(cell, index);
            require(inserted || it->second == index, "An existing voxel changed its output index");
        }
        require(foreground.width == foreground.size() && foreground.height == 1 && foreground.is_dense,
                "Incorrect foreground cloud metadata");
        require(differencer.getForegroundVoxelCount() == observations.size(),
                "Observed voxels must be retained, including unstable voxels");
        require(differencer.getFrameCount() == frame_count, "Incorrect total input frame count");
        require(&foreground == &differencer.getForegroundCloud(), "Getter must return the stored cloud");
    }
};

void checkAccumulation()
{
    for (const uint32_t threshold : {1u, 3u, 25u})
    {
        Differencer differencer(0.0f, threshold);
        Reference reference;
        reference.check(differencer, threshold);
        auto add = [&](const Cloud& frame)
        {
            differencer.addFrame(frame);
            reference.addFrame(frame);
            reference.check(differencer, threshold);
        };

        Cloud first;
        first.push_back(point(0.01f, 0.02f, 0.03f, 1));
        first.push_back(point(0.08f, 0.07f, 0.06f, 2)); // Same frame and same voxel.
        first.push_back(point(-0.01f, -0.11f, 0.21f, 3));
        first.push_back(point(std::numeric_limits<float>::quiet_NaN(), 0, 0, -1));
        first.push_back(point(0, std::numeric_limits<float>::infinity(), 0, -2));
        add(first);
        for (int i = 0; i < 30; ++i)
        {
            add(Cloud{}); // Old observations and candidate representatives must survive long gaps.
        }
        for (uint32_t i = 1; i <= threshold; ++i)
        {
            add(first);
        }
        const Cloud snapshot = differencer.getForegroundCloud();
        add(first);
        require(snapshot.size() == 2, "Repeated observations must not append more points to a voxel");

        std::mt19937 random(42);
        std::uniform_int_distribution<int> cell(-3, 3);
        std::uniform_real_distribution<float> offset(0.02f, 0.08f);
        for (int frame_id = 0; frame_id < 80; ++frame_id)
        {
            Cloud frame;
            for (int i = 0; i < 30; ++i)
            {
                const float x = cell(random) * 0.1f + offset(random);
                const float y = cell(random) * 0.1f + offset(random);
                const float z = cell(random) * 0.1f + offset(random);
                frame.push_back(point(x, y, z, 100 + frame_id * 30 + i));
            }
            add(frame);
        }

        differencer.resetForeground();
        reference = Reference{};
        reference.check(differencer, threshold);
        add(first); // Counts, representatives and output indices must all have reset.
    }
}

void checkStaticBackground()
{
    Differencer differencer(0.05f, 2);
    Cloud background;
    background.push_back(point(0.01f, 0.02f, 0.03f, 0));
    background.push_back(point(std::numeric_limits<float>::quiet_NaN(), 0, 0, -1));
    differencer.buildStaticMap(background);
    require(differencer.getStaticVoxelCount() == 1, "Invalid static points must be ignored");

    Cloud frame;
    frame.push_back(point(0.04f, 0.04f, 0.04f, 1)); // Inside the static voxel.
    frame.push_back(point(0.14f, 0.04f, 0.04f, 2)); // Inside its background tolerance.
    frame.push_back(point(0.16f, 0.04f, 0.04f, 3)); // Outside the tolerance.
    frame.push_back(point(0.41f, 0.42f, 0.43f, 4));
    differencer.addFrame(frame);
    require(differencer.getForegroundVoxelCount() == 2 && differencer.getForegroundCloud().empty(),
            "Static background filtering or stability threshold changed");
    differencer.addFrame(frame);
    require(differencer.getForegroundCloud().size() == 2, "Expected one representative per stable voxel");
    for (const auto& p : differencer.getForegroundCloud())
    {
        require(p.intensity == 3 || p.intensity == 4, "Background point leaked into the output");
    }
    differencer.resetForeground();
    require(differencer.getStaticVoxelCount() == 1, "Foreground reset must preserve the static map");
    differencer.addFrame(frame);
    require(differencer.getForegroundVoxelCount() == 2 && differencer.getForegroundCloud().empty(),
            "Foreground reset must clear the accumulated state");
    differencer.buildStaticMap(frame);
    require(differencer.getForegroundVoxelCount() == 0 && differencer.getForegroundCloud().empty() &&
            differencer.getFrameCount() == 0, "Static rebuild must reset the foreground");
    differencer.addFrame(frame);
    require(differencer.getForegroundVoxelCount() == 0, "Rebuilt static map was not applied");
}

void checkInputAliasing()
{
    sensa::VoxelMapDifferencer<pcl::PointXYZ> differencer(0.0f, 1);
    RawCloud frame;
    frame.emplace_back(0.01f, 0.02f, 0.03f);
    differencer.addFrame(frame);
    differencer.addFrame(differencer.getForegroundCloud());
    require(differencer.getForegroundCloud().size() == 1 && differencer.getForegroundVoxelCount() == 1,
            "Aliased foreground input was corrupted");
    require(differencer.getFrameCount() == 2, "Aliased input must count as one frame");
}

void checkRepresentativeUpdates()
{
    Differencer differencer(0.0f, 2);
    auto add = [&](Point p)
    {
        Cloud frame;
        frame.push_back(p);
        differencer.addFrame(frame);
    };

    Cloud first;
    first.push_back(point(0.01f, 0.02f, 0.03f, 11));
    first.push_back(point(0.02f, 0.03f, 0.04f, 12));
    differencer.addFrame(first);
    require(differencer.getForegroundCloud().empty(), "Same-frame points must count as one observation");
    add(point(0.005f, 0.005f, 0.005f, 21));
    require(differencer.getForegroundCloud().size() == 1 && differencer.getForegroundCloud()[0].intensity == 12,
            "Promotion must retain the best representative from earlier frames");
    add(point(0.05f, 0.05f, 0.05f, 31));
    require(differencer.getForegroundCloud().size() == 1 && differencer.getForegroundCloud()[0].intensity == 31,
            "A better representative must replace the existing output point");
    add(point(0.08f, 0.08f, 0.08f, 41));
    add(point(0.05f, 0.05f, 0.05f, 42));
    require(differencer.getForegroundCloud()[0].intensity == 31,
            "A worse or equally distant point must not replace the representative");

    sensa::VoxelMapDifferencer<SemanticPoint> semantic(0.0f, 1);
    SemanticCloud frame;
    frame.emplace_back(0.01f, 0.02f, 0.03f, 7);
    frame.emplace_back(0.05f, 0.05f, 0.05f, 42);
    frame.emplace_back(0.09f, 0.09f, 0.09f, 99);
    semantic.addFrame(frame);
    require(semantic.getForegroundCloud().size() == 1 && semantic.getForegroundCloud()[0].label == 42,
            "Representative selection must preserve semantic labels");
}

void checkRepeatedObservations()
{
    Differencer differencer(0.0f, 2);
    Cloud frame;
    for (int i = 0; i < 10000; ++i)
    {
        frame.push_back(point(0.01f + (i % 80) * 0.001f, 0.05f, 0.05f, i));
    }
    differencer.addFrame(frame);
    require(differencer.getForegroundCloud().empty() && differencer.getForegroundVoxelCount() == 1,
            "An unstable voxel must not retain every input point in the output");
    for (int i = 0; i < 20; ++i)
    {
        differencer.addFrame(frame);
        require(differencer.getForegroundCloud().size() == 1 && differencer.getForegroundVoxelCount() == 1,
                "Repeated scans of one voxel must not grow the cloud");
    }
}
} // namespace

int main()
{
    checkAccumulation();
    checkStaticBackground();
    checkInputAliasing();
    checkRepresentativeUpdates();
    checkRepeatedObservations();
    std::cout << "VoxelMapDifferencer representative point checks passed\n";
}
