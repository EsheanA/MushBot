// Dependency-free adapter so the identical planner can be tested without ROS.
#include "planner.hpp"
#include <iostream>
#include <iomanip>
#include <string>

struct Grasp {
    mushbot::Pose contact, pre;
    double radius_mm, radius_px, edge_px, rms_mm, tilt_deg;
};
struct Cap {
    unsigned id;
    std::vector<double> xyz_mm;
    std::vector<Grasp> grasps;
};

int main() {
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    std::size_t n, size, count;
    std::cin >> n;
    std::vector<Cap> caps(n);
    for (auto& cap : caps) {
        std::cin >> cap.id >> size >> count;
        cap.xyz_mm.resize(size);
        cap.grasps.resize(count);
        for (auto& x : cap.xyz_mm) std::cin >> x;
        for (auto& q : cap.grasps) {
            for (auto& x : q.contact) std::cin >> x;
            for (auto& x : q.pre) std::cin >> x;
            std::cin >> q.radius_mm >> q.radius_px >> q.edge_px >> q.rms_mm >> q.tilt_deg;
        }
    }
    mushbot::Removed removed;
    while (true) {
        auto p = mushbot::choose(caps, removed);
        if (!p.found) break;
        std::cout << p.cap << ' ' << p.index << ' ' << std::setprecision(17) << p.score
                  << ' ' << p.eligible << ' ' << p.available << '\n';
        if (!removed.insert(p.cap).second) return 2;
    }
}
