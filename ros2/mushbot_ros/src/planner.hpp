#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace mushbot {
using Pose = std::array<double, 16>;
using Removed = std::unordered_set<std::uint32_t>;

struct Result {
    bool found = false;
    std::uint32_t cap = 0, index = 0, eligible = 0, available = 0;
    double score = 0.0;
};

// Project a displacement onto one column of the tool's world rotation.
inline double local(const Pose& t, int axis, double x, double y, double z) {
    return t[axis]*x + t[axis+4]*y + t[axis+8]*z;
}

inline double approach(const Pose& t, const Pose& pre) {
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(t[i]) || !std::isfinite(pre[i]) ||
            (i % 4 != 3 && std::abs(t[i]-pre[i]) > 1e-7))
            throw std::invalid_argument("Expected finite poses with fixed orientation");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (std::abs(local(t, i, t[j], t[j+4], t[j+8]) - (i==j)) > 1e-7)
                throw std::invalid_argument("Invalid tool axes");
        }
    }
    const double x=pre[3]-t[3], y=pre[7]-t[7], z=pre[11]-t[11];
    const double distance = -local(t, 2, x, y, z);
    if (std::hypot(local(t,0,x,y,z), local(t,1,x,y,z)) > 1e-7 || distance < 0)
        throw std::invalid_argument("Expected straight approach along tool +Z");
    return distance;
}

inline bool intersects(const std::vector<double>& xyz, const Pose& t,
                       double radius, double length) {
    for (std::size_t i=0; i<xyz.size(); i+=3) {
        const double dx=xyz[i]-t[3], dy=xyz[i+1]-t[7], dz=xyz[i+2]-t[11];
        const double z=local(t,2,dx,dy,dz);
        if (z < -length || z > 0) continue;
        const double x=local(t,0,dx,dy,dz), y=local(t,1,dx,dy,dz);
        if (x*x + y*y <= radius*radius) return true;
    }
    return false;
}

// Accept generated ROS messages or the same data layout in a standalone test.
template<class Caps>
Result choose(const Caps& caps, const Removed& deposited) {
    Removed ids;
    for (const auto& c : caps) {
        if (!ids.insert(c.id).second || c.xyz_mm.empty() || c.xyz_mm.size()%3)
            throw std::invalid_argument("Duplicate cap ID or malformed point cloud");
        for (double x : c.xyz_mm)
            if (!std::isfinite(x)) throw std::invalid_argument("Non-finite coordinate");
    }
    for (auto id : deposited)
        if (!ids.count(id)) throw std::invalid_argument("Unknown deposited cap");
    Result best;
    for (const auto& cap : caps) {
        if (deposited.count(cap.id)) continue;
        bool available = false;
        for (std::size_t i=0; i<cap.grasps.size(); ++i) {
            const auto& q = cap.grasps[i];
            if (!(q.radius_mm>0 && q.radius_px>0 && q.edge_px>q.radius_px &&
                  q.rms_mm>=0 && q.rms_mm<=0.5 && q.tilt_deg>=0 && q.tilt_deg<=45) ||
                !std::isfinite(q.radius_mm) || !std::isfinite(q.edge_px)) continue;
            const double swept = 30.0 + approach(q.contact,q.pre);
            bool blocked = false;
            for (const auto& other : caps) {
                if (other.id == cap.id || deposited.count(other.id)) continue;
                if (intersects(other.xyz_mm,q.contact,q.radius_mm,swept)) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;
            const double score = 100*(0.5*(1-q.rms_mm/0.5) + 0.3*(1-q.tilt_deg/45)
                                      + 0.2*(1-q.radius_px/q.edge_px));
            ++best.eligible;
            available = true;
            if (!best.found || score > best.score) {
                best.found = true;
                best.cap = cap.id;
                best.index = static_cast<std::uint32_t>(i);
                best.score = score;
            }
        }
        if (available) ++best.available;
    }
    return best;
}
}  // namespace mushbot
