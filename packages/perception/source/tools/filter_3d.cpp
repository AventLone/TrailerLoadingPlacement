#include "free_space_detection/tools/filter_3d.h"
#include <algorithm>
#include <cmath>
#include <pcl/common/point_tests.h>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
float quantile(std::vector<float>& values, const double fraction)
{
    const auto index = static_cast<std::vector<float>::difference_type>(fraction * (values.size() - 1));
    const auto nth = values.begin() + index;
    std::ranges::nth_element(values, nth);
    return *nth;
}
}

namespace filter3d
{
void getCloud(const SemanticCloud& semantic_cloud, const int label, pcl::PointCloud<pcl::PointXYZ>& target_cloud)
{
    target_cloud.reserve(semantic_cloud.size());
    for (const auto& point : semantic_cloud.points)
    {
        if (point.label == label)
        {
            target_cloud.emplace_back(point.x, point.y, point.y);
        }
    }
}

void getCloud(const SemanticCloud& semantic_cloud, pcl::PointCloud<pcl::PointXYZRGB>& colored_cloud)
{
    colored_cloud.header = semantic_cloud.header;
    colored_cloud.is_dense = semantic_cloud.is_dense;
    colored_cloud.points.reserve(semantic_cloud.points.size());

    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_int_distribution<int> dist(0, 255);

    static std::unordered_map<int, std::tuple<uint8_t, uint8_t, uint8_t>> color_map; // map label -> (r,g,b)
    for (const auto& p : semantic_cloud.points)
    {
        uint8_t r, g, b;
        if (const auto it = color_map.find(p.label); it == color_map.end())
        {
            if (p.label == 0)
            {
                r = 255;
                g = 255;
                b = 255;
            }
            else
            {
                r = static_cast<uint8_t>(dist(gen));
                g = static_cast<uint8_t>(dist(gen));
                b = static_cast<uint8_t>(dist(gen));
            }
            color_map.emplace(p.label, std::make_tuple(r, g, b));
        }
        else
        {
            std::tie(r, g, b) = it->second;
        }

        pcl::PointXYZRGB q;
        q.x = p.x;
        q.y = p.y;
        q.z = p.z;
        q.r = r;
        q.g = g;
        q.b = b;
        colored_cloud.points.push_back(q);
    }

    colored_cloud.width = static_cast<uint32_t>(colored_cloud.points.size());
    colored_cloud.height = 1;
}

std::pair<float, float> getRange(const RawCloud& cloud, const int axis)
{
    if (axis < 0 || axis > 2)
    {
        throw std::invalid_argument("Point-cloud axis must be 0 (X), 1 (Y), or 2 (Z)");
    }

    std::vector<float> coordinates;
    coordinates.reserve(cloud.size());
    for (const auto& point : cloud)
    {
        if (pcl::isFinite(point))
        {
            coordinates.push_back(point.data[axis]);
        }
    }
    if (coordinates.empty())
    {
        throw std::invalid_argument("Point cloud has no finite points");
    }

    constexpr double tail_fraction = 0.005;
    return {quantile(coordinates, tail_fraction), quantile(coordinates, 1.0 - tail_fraction)};
}

void getMiddleCloud(const RawCloud& src, RawCloud& dst, const double ratio, const int axis)
{
    if (!(ratio >= 0.0 && ratio <= 1.0))
    {
        throw std::invalid_argument("Middle-cloud ratio must be in [0, 1]");
    }

    const auto [min_coordinate, max_coordinate] = getRange(src, axis);
    const double trim = 0.5 * (1.0 - ratio);
    const double lower = std::lerp(static_cast<double>(min_coordinate), static_cast<double>(max_coordinate), trim);
    const double upper = std::lerp(static_cast<double>(min_coordinate), static_cast<double>(max_coordinate), 1.0 - trim);

    RawCloud middle;
    middle.reserve(src.size());
    for (const auto& point : src)
    {
        const float coordinate = point.data[axis];
        if (coordinate >= lower && coordinate <= upper && pcl::isFinite(point))
        {
            middle.push_back(point);
        }
    }
    dst = std::move(middle);
}

}