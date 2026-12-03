#include "localization/tools/UniformPointCloudMap.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
void require(const bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

std::size_t addFrame(UniformPointCloudMap& map, const std::initializer_list<pcl::PointXYZ> points)
{
    RawCloud frame;
    for (const auto& point : points)
    {
        frame.push_back(point);
    }
    return map.insert(frame);
}

void checkIncrementalSpacing()
{
    UniformPointCloudMap map;
    const pcl::PointXYZ first(-0.02f, -0.02f, -0.02f);
    const pcl::PointXYZ same_cell(-0.095f, -0.095f, -0.095f);
    const pcl::PointXYZ new_surface(0.081f, -0.02f, -0.02f);
    require(addFrame(map, {first, {0.025f, 0.025f, 0.025f}, same_cell}) == 0,
            "First frame contains only valid points");
    require(addFrame(map, {{-0.19f, -0.095f, -0.095f}, first, new_surface}) == 0,
            "Second frame contains only valid points");

    const auto& cloud = map.cloud();
    require(cloud.size() == 3 && cloud.width == 3 && cloud.height == 1, "Expected an unorganized three-point map");
    require(cloud[0].getVector3fMap() == first.getVector3fMap() &&
            cloud[1].getVector3fMap() == same_cell.getVector3fMap() &&
            cloud[2].getVector3fMap() == new_surface.getVector3fMap(),
            "Close points across cell faces/corners must be rejected without moving retained samples");
}

void checkThresholdAndInvalidPoints()
{
    UniformPointCloudMap map;
    const float below = std::nextafter(0.10f, 0.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float huge = std::numeric_limits<float>::max();
    require(addFrame(map, {{nan, 0.0f, 0.0f}, {0.0f, inf, 0.0f}, {0.0f, 0.0f, -huge},
                           {0.0f, 0.0f, 0.0f}, {below, 0.0f, 0.0f}, {0.10f, 0.0f, 0.0f}}) == 3,
            "Invalid points must be reported without dropping valid points");
    require(map.cloud().size() == 2 && map.cloud()[1].x == 0.10f,
            "Minimum spacing is 10 cm");
}
}

int main()
{
    try
    {
        checkIncrementalSpacing();
        checkThresholdAndInvalidPoints();
    }
    catch (const std::exception& exception)
    {
        std::cerr << exception.what() << '\n';
        return 1;
    }
    return 0;
}
