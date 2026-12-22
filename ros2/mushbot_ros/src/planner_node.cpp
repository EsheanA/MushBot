#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "mushbot_ros/msg/scene.hpp"
#include "mushbot_ros/srv/next_pick.hpp"
#include "planner.hpp"

using Scene = mushbot_ros::msg::Scene;
using NextPick = mushbot_ros::srv::NextPick;

class Planner : public rclcpp::Node {
public:
    Planner() : Node("grasp_planner") {
        input_ = create_subscription<Scene>(
            "/mushbot/scene", rclcpp::QoS(1).reliable().transient_local(),
            [this](Scene::ConstSharedPtr scene) {
                scene_ = scene;
                RCLCPP_INFO(get_logger(), "Received %zu caps", scene_->caps.size());
            });
        service_ = create_service<NextPick>("/mushbot/next_pick",
            [this](NextPick::Request::SharedPtr req, NextPick::Response::SharedPtr out) {
                if (!scene_ || req->scene_id != scene_->scene_id) return;
                out->ready = true;
                try {
                    mushbot::Removed removed(req->deposited.begin(), req->deposited.end());
                    auto pick = mushbot::choose(scene_->caps, removed);
                    out->found = pick.found;
                    out->cap_id = pick.cap;
                    out->candidate_index = pick.index;
                    out->score = pick.score;
                    out->eligible = pick.eligible;
                    out->available_caps = pick.available;
                    RCLCPP_INFO(get_logger(), "%u eligible grasps on %u caps",
                                pick.eligible, pick.available);
                } catch (const std::exception& e) {
                    out->error = e.what();
                }
            });
    }
private:
    Scene::ConstSharedPtr scene_;
    rclcpp::Subscription<Scene>::SharedPtr input_;
    rclcpp::Service<NextPick>::SharedPtr service_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<Planner>());
    rclcpp::shutdown();
}
