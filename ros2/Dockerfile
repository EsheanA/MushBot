FROM ros:humble-ros-base-jammy
SHELL ["/bin/bash", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ cmake python3-colcon-common-extensions python3-numpy python3-scipy \
    ros-humble-rosidl-default-generators ros-humble-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /ws
COPY mushbot_ros/ src/mushbot_ros/
RUN source /opt/ros/humble/setup.bash && colcon build --executor sequential \
    --cmake-args -DCMAKE_BUILD_TYPE=Release && source install/setup.bash \
    && python3 -c "from mushbot_ros.msg import Scene, Cap, Grasp; from mushbot_ros.srv import NextPick"
COPY start.sh verify.py /ws/
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["bash", "/ws/start.sh"]
