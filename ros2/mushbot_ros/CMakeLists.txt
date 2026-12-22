cmake_minimum_required(VERSION 3.8)
project(mushbot_ros)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Grasp.msg" "msg/Cap.msg" "msg/Scene.msg" "srv/NextPick.srv")
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

add_executable(grasp_planner src/planner_node.cpp)
target_compile_features(grasp_planner PRIVATE cxx_std_17)
ament_target_dependencies(grasp_planner rclcpp)
target_link_libraries(grasp_planner "${cpp_typesupport_target}")
install(TARGETS grasp_planner DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/perception_node.py scripts/simulation_node.py
        DESTINATION lib/${PROJECT_NAME})
ament_export_dependencies(rosidl_default_runtime)
ament_package()
